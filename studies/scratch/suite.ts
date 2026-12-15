import type { BackboneInterface, TokenizerInterface } from '@orkestrel/infer'
import type { RowProvenance } from '@orkestrel/train'
import type {
	RevisionDocument,
	RevisionDocumentObservation,
	RevisionGold,
	RevisionLayoutContent,
	RevisionLayoutFact,
	RevisionLayoutPairResult,
	RevisionLayoutPlan,
	RevisionPDFBlock,
	RevisionPDFPage,
	RevisionPDFRow,
	RevisionPair,
	RevisionPlanKind,
	RevisionPolarity,
	RevisionRecord,
	RevisionVerdict,
} from '../revision/types.ts'
import type {
	ScratchLeakageResult,
	ScratchLook,
	ScratchMemorizationResult,
	ScratchSealedLayout,
	ScratchSlice,
	ScratchSuite,
	ScratchSuiteBuildResult,
	ScratchSuitePair,
} from './types.ts'
import { isBoolean, isFiniteNumber, isString, seededRandom } from '@orkestrel/contract'
import { digestBytes, InferError, UTF8_ENCODER } from '@orkestrel/infer'
import { scanNumbers } from '@orkestrel/interpret'
import { checkRowProvenance, scanSealedOverlap } from '@orkestrel/train'
import { EXTRACTION_DOMAINS, EXTRACTION_DOMAIN_SPECS } from '../extraction/constants.ts'
import { createExtractionReasonBundle } from '../extraction/factories.ts'
import {
	REVISION_PDF_BODY_WIDTH,
	REVISION_PDF_LEADING_FACTOR,
	REVISION_PDF_PAGE,
} from '../revision/constants.ts'
import {
	buildRevisionPDF,
	buildRevisionPDFHeading,
	buildRevisionPDFLines,
	buildRevisionPDFRow,
	computeRevisionPDFBottom,
	evaluateRevisionConclusion,
	extractRevisionPDFText,
	pickRevisionFreeNumber,
	readRevisionRange,
	renderRevisionFact,
	renderRevisionIdentity,
	stackRevisionPDFRows,
	wrapRevisionPDFText,
} from '../revision/helpers.ts'
import {
	buildBalancedRevisionSubject,
	buildRevisionDistractor,
	buildRevisionDocumentObservation,
	buildRevisionFillerNarrator,
	buildRevisionFillerSentences,
	buildRevisionLayoutFacts,
	buildRevisionLayoutPair,
	checkRevisionLayoutDocument,
	checkRevisionTierBudget,
	selectRevisionDistractorCategory,
} from '../revision/seeders.ts'
import {
	SCRATCH_LOOK_LIMIT,
	SCRATCH_OVERLAP_WINDOWS,
	SCRATCH_RUNGS,
	SCRATCH_SEALED_LAYOUTS,
	SCRATCH_SEALED_SEED,
	SCRATCH_SEALED_SERIAL_OFFSET,
	SCRATCH_SEEDS,
	SCRATCH_SUITE_PAIRS,
	SCRATCH_TIER1_TRAIN_LAYOUTS,
} from './constants.ts'
import {
	buildScratchSubjectKey,
	checkScratchShardLeakage,
	renderScratchPairExample,
} from './corpus.ts'

const SCRATCH_PROVENANCE_DATE = '2026-12-13'
const SCRATCH_SUITE_RETRY_LIMIT = 1000
const SCRATCH_SEALED_BOTTOM_LIMIT = 140
const SCRATCH_L37_LEFT_X = 54
const SCRATCH_L37_LEFT_WIDTH = 210
const SCRATCH_L37_RIGHT_X = 290
const SCRATCH_L37_RIGHT_WIDTH = 268
const SCRATCH_L38_REF_X = 370
const SCRATCH_L38_REF_WIDTH = 188
const SCRATCH_L38_CALLOUT_X = 78
const SCRATCH_L38_CALLOUT_WIDTH = 456
const SCRATCH_L39_LEFT_WIDTH = 266
const SCRATCH_L39_RIGHT_X = 348
const SCRATCH_L39_RIGHT_WIDTH = 210

function checkPositiveSafeInteger(value: number, label: string, minimum = 1): void {
	if (!Number.isSafeInteger(value) || value < minimum) {
		throw new InferError(`${label} must be an integer >= ${minimum}, received ${value}.`, {
			code: 'ARGUMENT',
			context: { label, value, minimum },
		})
	}
}

function measureRowHeight(row: RevisionPDFRow): number {
	return row[1] * REVISION_PDF_LEADING_FACTOR * row[2].length + row[3]
}

function paginateRowsAcrossColumn(
	rows: readonly RevisionPDFRow[],
	top: number,
	bottomLimit: number,
): ReadonlyArray<readonly RevisionPDFRow[]> {
	if (rows.length === 0) {
		return Object.freeze([Object.freeze([])])
	}
	const chunks: RevisionPDFRow[][] = []
	const state: { current: RevisionPDFRow[]; y: number } = { current: [], y: top }
	for (const row of rows) {
		const height = measureRowHeight(row)
		if (state.current.length > 0 && state.y - height < bottomLimit) {
			chunks.push(state.current)
			state.current = [row]
			state.y = top - height
		} else {
			state.current.push(row)
			state.y -= height
		}
	}
	if (state.current.length > 0) {
		chunks.push(state.current)
	}
	return Object.freeze(chunks.map((chunk) => Object.freeze(chunk)))
}

function paginateSealedFillerPages(
	filler: readonly string[],
	title: string,
): readonly RevisionPDFPage[] {
	if (filler.length === 0) {
		return Object.freeze([])
	}
	const size = REVISION_PDF_PAGE.font.body
	const lines = filler.flatMap((entry) =>
		wrapRevisionPDFText(entry, size, REVISION_PDF_BODY_WIDTH, false),
	)
	if (lines.length === 0) {
		return Object.freeze([])
	}
	const top = 716
	const leading = size * REVISION_PDF_LEADING_FACTOR
	const capacity = Math.max(1, Math.floor((top - SCRATCH_SEALED_BOTTOM_LIMIT) / leading))
	const pages: RevisionPDFPage[] = []
	for (let offset = 0; offset < lines.length; offset += capacity) {
		const slice = lines.slice(offset, offset + capacity)
		pages.push({
			blocks: stackRevisionPDFRows(REVISION_PDF_PAGE.margins.left, top, [
				buildRevisionPDFHeading(`${title} - context appendix`, 8, size),
				buildRevisionPDFLines(size, slice, 0),
			]),
		})
	}
	return Object.freeze(pages)
}

function buildScratchSealedFrame(
	content: RevisionLayoutContent,
	pageNumber: number,
	total: number,
): readonly RevisionPDFBlock[] {
	const left = REVISION_PDF_PAGE.margins.left
	return [
		{
			x: left,
			y: 764,
			size: 8,
			font: 'F2',
			leading: 11,
			lines: [`Docket ${content.serial} // Ref ${content.reference}`],
		},
		{
			x: left,
			y: 36,
			size: 8,
			font: 'F1',
			leading: 11,
			lines: ['Sealed archive verification copy'],
		},
		{
			x: 470,
			y: 36,
			size: 8,
			font: 'F1',
			leading: 11,
			lines: [`Sheet ${pageNumber} / ${total}`],
		},
	]
}

function attachScratchSealedFrames(
	content: RevisionLayoutContent,
	pages: readonly RevisionPDFPage[],
): readonly RevisionPDFPage[] {
	const total = pages.length
	return Object.freeze(
		pages.map((page, index) => ({
			blocks: [...page.blocks, ...buildScratchSealedFrame(content, index + 1, total)],
		})),
	)
}

function renderLayoutL37(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const body = REVISION_PDF_PAGE.font.body
	const top = 720
	const head: readonly RevisionPDFRow[] = [
		buildRevisionPDFHeading(`${content.title} - manifest register`, 10),
	]
	const colTop = computeRevisionPDFBottom(top, head)
	const leftPanel: readonly RevisionPDFRow[] = [
		buildRevisionPDFHeading('Register metadata', 6, body),
		buildRevisionPDFRow(9, `Serial ${content.serial}.`, SCRATCH_L37_LEFT_WIDTH, 4),
		buildRevisionPDFRow(9, `Reference ${content.reference}.`, SCRATCH_L37_LEFT_WIDTH, 4),
		buildRevisionPDFRow(9, 'Docket status: sealed manifest.', SCRATCH_L37_LEFT_WIDTH, 4),
		buildRevisionPDFRow(
			9,
			`Form ID KT-${pickRevisionFreeNumber(410, content, 1)}.`,
			SCRATCH_L37_LEFT_WIDTH,
			4,
		),
	]
	const rightHead: readonly RevisionPDFRow[] = [
		buildRevisionPDFHeading('Observation facts', 6, body),
	]
	const rightStart = computeRevisionPDFBottom(colTop, rightHead)
	const factRows = content.facts.map((fact) =>
		buildRevisionPDFRow(body, `${renderRevisionFact(fact, true)}.`, SCRATCH_L37_RIGHT_WIDTH, 8),
	)
	const factPages = paginateRowsAcrossColumn(factRows, rightStart, SCRATCH_SEALED_BOTTOM_LIMIT)
	const distractorText = (content.distractors ?? [])
		.map((entry) => entry.text)
		.join(' ')
		.trim()
	const remarkText =
		distractorText.length > 0 ? distractorText : 'Manifest register verified against docket.'
	const remarkRows: readonly RevisionPDFRow[] = [
		buildRevisionPDFHeading('Remarks', 4, 9),
		buildRevisionPDFRow(9, remarkText, REVISION_PDF_BODY_WIDTH, 4),
	]
	const basePages: RevisionPDFPage[] = factPages.map((chunk, pageIndex) => {
		const isLast = pageIndex === factPages.length - 1
		return {
			blocks: [
				...stackRevisionPDFRows(SCRATCH_L37_LEFT_X, top, head),
				...stackRevisionPDFRows(SCRATCH_L37_LEFT_X, colTop, leftPanel),
				...stackRevisionPDFRows(SCRATCH_L37_RIGHT_X, colTop, rightHead),
				...stackRevisionPDFRows(SCRATCH_L37_RIGHT_X, rightStart, chunk),
				...(isLast ? stackRevisionPDFRows(SCRATCH_L37_LEFT_X, 115, remarkRows) : []),
			],
		}
	})
	const fillerPages = paginateSealedFillerPages(content.filler ?? [], content.title)
	return attachScratchSealedFrames(content, [...basePages, ...fillerPages])
}

function buildL38AddendumRows(content: RevisionLayoutContent): readonly RevisionPDFRow[] {
	const body = REVISION_PDF_PAGE.font.body
	const firstNumeric = content.facts.find((fact) => fact.numeric)
	const range = firstNumeric === undefined ? undefined : readRevisionRange(content, firstNumeric)
	const unitSuffix =
		firstNumeric === undefined || firstNumeric.unit === ''
			? ''
			: `${REVISION_PDF_PAGE.spacer}${firstNumeric.unit.replaceAll(' ', REVISION_PDF_PAGE.spacer)}`
	const rangeRows: readonly RevisionPDFRow[] =
		firstNumeric === undefined || range === undefined
			? []
			: [
					buildRevisionPDFRow(
						9,
						`Prior ${firstNumeric.label.toLowerCase()} readings ranged from ${range.low} to ${range.high}${unitSuffix}.`,
						SCRATCH_L38_CALLOUT_WIDTH,
						4,
					),
				]
	const distractorText = (content.distractors ?? [])
		.map((entry) => entry.text)
		.join(' ')
		.trim()
	const distractorRows: readonly RevisionPDFRow[] =
		distractorText.length === 0
			? []
			: [buildRevisionPDFRow(9, distractorText, SCRATCH_L38_CALLOUT_WIDTH, 4)]
	return [buildRevisionPDFHeading('[Addendum]', 6, body), ...rangeRows, ...distractorRows]
}

function renderLayoutL38(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const left = REVISION_PDF_PAGE.margins.left
	const body = REVISION_PDF_PAGE.font.body
	const top = 720
	const leftHead: readonly RevisionPDFRow[] = [
		buildRevisionPDFHeading(`${content.title} - audit-trail dossier`, 6),
		buildRevisionPDFLines(body, [renderRevisionIdentity(content)], 10),
	]
	const refBox: readonly RevisionPDFRow[] = [
		buildRevisionPDFHeading('Reference box', 6, body),
		buildRevisionPDFRow(9, `Serial ${content.serial}.`, SCRATCH_L38_REF_WIDTH, 4),
		buildRevisionPDFRow(9, `Reference ${content.reference}.`, SCRATCH_L38_REF_WIDTH, 4),
		buildRevisionPDFRow(9, 'Audit ledger: sealed dossier.', SCRATCH_L38_REF_WIDTH, 4),
		buildRevisionPDFRow(
			9,
			`Batch ID BX-${pickRevisionFreeNumber(520, content, 1)}.`,
			SCRATCH_L38_REF_WIDTH,
			4,
		),
	]
	const bodyTop =
		Math.min(computeRevisionPDFBottom(top, leftHead), computeRevisionPDFBottom(top, refBox)) - 12
	const ledgerRows: readonly RevisionPDFRow[] = content.facts.map((fact, index) =>
		buildRevisionPDFRow(
			body,
			`[${index + 1}] ${renderRevisionFact(fact, true)}.`,
			REVISION_PDF_BODY_WIDTH,
			8,
		),
	)
	const ledgerPages = paginateRowsAcrossColumn(ledgerRows, bodyTop, SCRATCH_SEALED_BOTTOM_LIMIT)
	const addendumRows = buildL38AddendumRows(content)
	const addendumHeight = addendumRows.reduce((sum, row) => sum + measureRowHeight(row), 0)
	const lastChunk = ledgerPages.at(-1) ?? []
	const lastChunkBottom = computeRevisionPDFBottom(bodyTop, lastChunk) - 12
	const addendumFitsOnLast = lastChunkBottom - addendumHeight >= 70
	const basePages: RevisionPDFPage[] = ledgerPages.map((chunk, pageIndex) => {
		const isLast = pageIndex === ledgerPages.length - 1
		return {
			blocks: [
				...(pageIndex === 0
					? [
							...stackRevisionPDFRows(left, top, leftHead),
							...stackRevisionPDFRows(SCRATCH_L38_REF_X, top, refBox),
						]
					: stackRevisionPDFRows(left, top, [
							buildRevisionPDFHeading(`${content.title} - audit-trail dossier`, 6),
						])),
				...stackRevisionPDFRows(left, bodyTop, chunk),
				...(isLast && addendumFitsOnLast
					? stackRevisionPDFRows(SCRATCH_L38_CALLOUT_X, lastChunkBottom, addendumRows)
					: []),
			],
		}
	})
	if (!addendumFitsOnLast) {
		basePages.push({
			blocks: stackRevisionPDFRows(SCRATCH_L38_CALLOUT_X, 710, addendumRows),
		})
	}
	const fillerPages = paginateSealedFillerPages(content.filler ?? [], content.title)
	return attachScratchSealedFrames(content, [...basePages, ...fillerPages])
}

function renderLayoutL39(content: RevisionLayoutContent): readonly RevisionPDFPage[] {
	const left = REVISION_PDF_PAGE.margins.left
	const body = REVISION_PDF_PAGE.font.body
	const stripY = 720
	const stripBlocks: readonly RevisionPDFBlock[] = [
		...stackRevisionPDFRows(left, stripY, [
			buildRevisionPDFLines(body, [`Serial ${content.serial} |`], 0, 'F2'),
		]),
		...stackRevisionPDFRows(185, stripY, [
			buildRevisionPDFLines(body, [`${content.title} |`], 0, 'F2'),
		]),
		...stackRevisionPDFRows(395, stripY, [buildRevisionPDFLines(body, ['Sealed record'], 0, 'F2')]),
		...stackRevisionPDFRows(left, 702, [
			buildRevisionPDFLines(
				9,
				[`Reference ${content.reference} | Sheet ID MR-${pickRevisionFreeNumber(640, content, 1)}`],
				12,
			),
		]),
	]
	const boxTop = 674
	const factHead: readonly RevisionPDFRow[] = [buildRevisionPDFHeading('Primary facts', 6, body)]
	const factStart = computeRevisionPDFBottom(boxTop, factHead)
	const factRows = content.facts.map((fact) =>
		buildRevisionPDFRow(body, `${renderRevisionFact(fact, true)}.`, SCRATCH_L39_LEFT_WIDTH, 8),
	)
	const factPages = paginateRowsAcrossColumn(factRows, factStart, SCRATCH_SEALED_BOTTOM_LIMIT)
	const distractorText = (content.distractors ?? [])
		.map((entry) => entry.text)
		.join(' ')
		.trim()
	const rightBoxRows: readonly RevisionPDFRow[] = [
		buildRevisionPDFHeading('Auxiliary notices', 6, body),
		buildRevisionPDFRow(
			9,
			distractorText.length > 0 ? distractorText : 'No auxiliary notices recorded.',
			SCRATCH_L39_RIGHT_WIDTH,
			6,
		),
	]
	const filler = content.filler ?? []
	const firstFiller = filler[0]
	const lastFactBottom = computeRevisionPDFBottom(factStart, factPages.at(-1) ?? [])
	const rightBoxBottom = computeRevisionPDFBottom(boxTop, rightBoxRows)
	const fillerTop = Math.min(lastFactBottom, rightBoxBottom) - 18
	const inlineFillerRows: readonly RevisionPDFRow[] =
		filler.length === 0
			? [
					buildRevisionPDFHeading('Context prose', 4, 9),
					buildRevisionPDFRow(9, 'Context narrative: none.', REVISION_PDF_BODY_WIDTH, 4),
				]
			: firstFiller !== undefined && filler.length === 1 && fillerTop >= 150
				? [
						buildRevisionPDFHeading('Context prose', 4, 9),
						buildRevisionPDFRow(9, firstFiller, REVISION_PDF_BODY_WIDTH, 4),
					]
				: []
	const basePages: RevisionPDFPage[] = factPages.map((chunk, pageIndex) => {
		const isFirst = pageIndex === 0
		const isLast = pageIndex === factPages.length - 1
		return {
			blocks: [
				...stripBlocks,
				...stackRevisionPDFRows(left, boxTop, factHead),
				...stackRevisionPDFRows(left, factStart, chunk),
				...(isFirst ? stackRevisionPDFRows(SCRATCH_L39_RIGHT_X, boxTop, rightBoxRows) : []),
				...(isLast && inlineFillerRows.length > 0
					? stackRevisionPDFRows(left, fillerTop, inlineFillerRows)
					: []),
			],
		}
	})
	const extraFillerPages =
		filler.length > 0 && inlineFillerRows.length === 0
			? paginateSealedFillerPages(filler, content.title)
			: Object.freeze([])
	return attachScratchSealedFrames(content, [...basePages, ...extraFillerPages])
}

async function buildScratchSealedPair(options: {
	readonly plan: RevisionLayoutPlan
	readonly layout: ScratchSealedLayout
	readonly reason: ReturnType<typeof createExtractionReasonBundle>['reason']
	readonly definitions: ReturnType<typeof createExtractionReasonBundle>['definitions']
	readonly narrator: ReturnType<typeof buildRevisionFillerNarrator>
	readonly random: ReturnType<typeof seededRandom>
}): Promise<RevisionLayoutPairResult> {
	const { plan, layout, reason, definitions, narrator, random } = options
	const meta = EXTRACTION_DOMAIN_SPECS[plan.domain]
	const serialBase = 160_000 + plan.index * 10
	const subject = buildBalancedRevisionSubject(plan.domain, plan.polarity, random, false)
	const values: Record<string, number | string | boolean> = {}
	for (const [key, value] of Object.entries(subject)) {
		if (isFiniteNumber(value) || isString(value) || isBoolean(value)) {
			values[key] = value
		}
	}
	const field = meta.numericFields[(plan.cell + plan.index) % meta.numericFields.length]
	if (field === undefined) {
		throw new InferError(`Missing numeric field for sealed pair in domain "${plan.domain}".`, {
			code: 'ARGUMENT',
		})
	}
	const primary = Number(values[field])
	const decimal = field === 'draft' || field === 'ratio' || field === 'temperature'
	const conflict = decimal ? Number((primary + 3.4).toFixed(1)) : Math.round(primary + 25)
	const abstain = plan.kind === 'abstain'
	const pairId = `v53-sealed-${layout.toLowerCase()}-${plan.domain}-${String(plan.index).padStart(6, '0')}`
	const docConfigs: ReadonlyArray<{
		readonly suffix: 'a' | 'b'
		readonly serial: number
		readonly reference: number
		readonly tally: 'single' | 'conflict' | 'agree'
		readonly categoryShift: number
		readonly saltOffset: number
	}> = [
		{
			suffix: 'a',
			serial: serialBase + 1,
			reference: serialBase + 2,
			tally: 'single',
			categoryShift: 2,
			saltOffset: 0,
		},
		{
			suffix: 'b',
			serial: serialBase + 3,
			reference: serialBase + 4,
			tally: abstain ? 'conflict' : 'agree',
			categoryShift: 0,
			saltOffset: 1,
		},
	]
	const docs: Array<{
		readonly document: RevisionDocument
		readonly observation: RevisionDocumentObservation
	}> = []
	for (const cfg of docConfigs) {
		const docId = `${pairId}-${cfg.suffix}`
		const reserved = [
			cfg.serial,
			cfg.reference,
			...meta.numericFields.map((key) => Number(values[key])),
			...(cfg.tally === 'conflict' || cfg.tally === 'agree' ? [conflict] : []),
		]
		const lure = cfg.tally === 'agree' ? conflict : undefined
		const extra = buildRevisionDistractor(
			'holdout',
			selectRevisionDistractorCategory(plan.spin, cfg.categoryShift),
			plan.domain,
			field,
			new Set(reserved),
			random,
			lure,
		)
		const second = cfg.tally === 'conflict' ? conflict : cfg.tally === 'agree' ? primary : undefined
		const facts: readonly RevisionLayoutFact[] = buildRevisionLayoutFacts(
			plan.domain,
			values,
			'Logged',
			field,
			second,
			true,
		)
		const content: RevisionLayoutContent = {
			id: docId,
			title: meta.title,
			serial: cfg.serial,
			reference: cfg.reference,
			facts,
			taken: [...reserved, ...extra.ignored.map((entry) => entry.value)],
			salt: plan.index * 2 + cfg.saltOffset,
			filler: buildRevisionFillerSentences(narrator, 'holdout', 'short', random),
			distractors: [extra.sentence],
		}
		const pages = renderScratchSealedPDFPages(layout, content)
		const extracted = await extractRevisionPDFText(buildRevisionPDF(pages))
		if (extracted.unmapped > 0 || extracted.text.trim() === '') {
			throw new InferError(`PDF extraction of "${docId}" left unmapped glyphs or no text.`, {
				code: 'FORMAT',
			})
		}
		const baseObs = buildRevisionDocumentObservation(
			plan.domain,
			cfg.serial,
			cfg.reference,
			values,
			cfg.tally === 'conflict' ? field : undefined,
			cfg.tally === 'conflict' ? conflict : undefined,
		)
		const observation: RevisionDocumentObservation = Object.freeze({
			...baseObs,
			slots: Object.freeze(
				cfg.tally === 'agree'
					? { ...baseObs.slots, [field]: Object.freeze([primary, primary]) }
					: baseObs.slots,
			),
			ignored: Object.freeze([...extra.ignored]),
		})
		const record: RevisionRecord | undefined =
			cfg.tally === 'conflict'
				? undefined
				: Object.freeze({
						serial: cfg.serial,
						reference: cfg.reference,
						values: Object.freeze({ ...values }),
					})
		checkRevisionLayoutDocument(
			docId,
			plan.domain,
			extracted.text,
			record,
			observation,
			scanNumbers,
		)
		checkRevisionTierBudget(docId, 'short', extracted.text)
		const digest = await digestBytes(UTF8_ENCODER.encode(extracted.text))
		const provenance: RowProvenance = Object.freeze({
			source: `orkestrel-scratch-tier1-sealed-${plan.domain}`,
			licence: 'MIT',
			generator: 'orkestrel-scratch-tier1',
			date: SCRATCH_PROVENANCE_DATE,
			digest,
		})
		checkRowProvenance(provenance)
		docs.push({
			document: Object.freeze({
				id: docId,
				domain: plan.domain,
				text: extracted.text,
				provenance,
			}),
			observation,
		})
	}
	const firstDoc = docs[0]
	const secondDoc = docs[1]
	if (firstDoc === undefined || secondDoc === undefined) {
		throw new InferError(`Failed to construct sealed pair documents for "${pairId}".`, {
			code: 'FORMAT',
		})
	}
	const pair: RevisionPair = Object.freeze({
		id: pairId,
		domain: plan.domain,
		split: 'unseen',
		skeleton: `sealed:${layout}`,
		tier: 'short',
		span: 'adjacent',
		first: firstDoc.document,
		second: secondDoc.document,
	})
	const verdict: RevisionVerdict = abstain
		? 'abstain'
		: evaluateRevisionConclusion(plan.domain, subject, reason, definitions)
	const gold: RevisionGold = Object.freeze({
		pair: pairId,
		relation: abstain ? 'ambiguous' : 'corroborated',
		verdict,
		subject,
		first: Object.freeze({
			serial: serialBase + 1,
			reference: serialBase + 2,
			values: Object.freeze({ ...values }),
		}),
		...(abstain
			? {}
			: {
					second: Object.freeze({
						serial: serialBase + 3,
						reference: serialBase + 4,
						values: Object.freeze({ ...values }),
					}),
				}),
		observations: Object.freeze({
			first: firstDoc.observation,
			second: secondDoc.observation,
		}),
	})
	return Object.freeze({ split: 'holdout', pair, gold })
}

async function buildSuitePairRecord(
	result: RevisionLayoutPairResult,
	layout: string,
	slice: ScratchSlice,
	date: string,
): Promise<ScratchSuitePair> {
	const text = renderScratchPairExample(result)
	const pairDigest = await digestBytes(UTF8_ENCODER.encode(text))
	const provenance: RowProvenance = Object.freeze({
		source: `orkestrel-scratch-tier1-sealed-${slice}-${result.pair.domain}`,
		licence: 'MIT',
		generator: 'orkestrel-scratch-tier1',
		date,
		digest: pairDigest,
	})
	checkRowProvenance(provenance)
	return Object.freeze({
		id: result.pair.id,
		layout,
		domain: result.pair.domain,
		slice,
		text,
		documents: Object.freeze([result.pair.first.text, result.pair.second.text]),
		provenance,
	})
}

function selectGreedyTokenId(logits: Float32Array): number {
	const best = { id: 0, score: Number.NEGATIVE_INFINITY }
	for (let index = 0; index < logits.length; index += 1) {
		const value = logits[index]
		if (value !== undefined && value > best.score) {
			best.score = value
			best.id = index
		}
	}
	return best.id
}

function collectTokenizerStopIds(tokenizer: TokenizerInterface): ReadonlySet<number> {
	const stops = new Set<number>(tokenizer.ends)
	if (tokenizer.end !== undefined) {
		stops.add(tokenizer.end)
	}
	return stops
}

async function greedyDecodeCompletion(
	backbone: BackboneInterface,
	tokenizer: TokenizerInterface,
	promptIds: readonly number[],
	maxTokens: number,
	stopOnNewline: boolean,
): Promise<string> {
	const stops = collectTokenizerStopIds(tokenizer)
	const sequence = [...promptIds]
	const generated: number[] = []
	for (let step = 0; step < maxTokens; step += 1) {
		if (sequence.length >= backbone.limit) {
			break
		}
		const logits = await backbone.predict(sequence)
		const nextId = selectGreedyTokenId(logits)
		if (stops.has(nextId)) {
			break
		}
		generated.push(nextId)
		sequence.push(nextId)
		if (stopOnNewline && tokenizer.decode(generated).includes('\n')) {
			break
		}
	}
	return tokenizer.decode(generated)
}

function countMaxWords(texts: readonly string[]): number {
	const state = { max: 0 }
	for (const text of texts) {
		const words = text.toLowerCase().match(/[a-z0-9]+/gu) ?? []
		if (words.length > state.max) {
			state.max = words.length
		}
	}
	return state.max
}

function computeLongestSharedWordNgram(
	candidates: readonly string[],
	trainTexts: readonly string[],
): number {
	if (candidates.length === 0 || trainTexts.length === 0) {
		return 0
	}
	const upper = Math.min(countMaxWords(candidates), countMaxWords(trainTexts))
	if (upper < 1) {
		return 0
	}
	const bounds = { low: 1, high: upper, best: 0 }
	while (bounds.low <= bounds.high) {
		const mid = Math.floor((bounds.low + bounds.high) / 2)
		const overlap = scanSealedOverlap(candidates, trainTexts, mid)
		if (!overlap.clean) {
			bounds.best = mid
			bounds.low = mid + 1
		} else {
			bounds.high = mid - 1
		}
	}
	return bounds.best
}

/**
 * Renders the three sealed unseen PDF 1.4 page geometries (`L37`–`L39`) over a `RevisionLayoutContent` payload.
 *
 * @param layout - Sealed unseen layout identifier (`L37`, `L38`, or `L39`)
 * @param content - Serial, reference, labeled facts, distractors, and optional filler prose
 * @returns Ordered PDF 1.4 page descriptors ready for `buildRevisionPDF`
 */
export function renderScratchSealedPDFPages(
	layout: ScratchSealedLayout,
	content: RevisionLayoutContent,
): readonly RevisionPDFPage[] {
	switch (layout) {
		case 'L37':
			return renderLayoutL37(content)
		case 'L38':
			return renderLayoutL38(content)
		case 'L39':
			return renderLayoutL39(content)
	}
}

/**
 * Builds the two-regime sealed evaluation suite (`L37`–`L39` unseen layouts plus fresh seen-layout pairs) on the third disjoint serial band.
 *
 * @param options - Train and dev texts, optional subject/result guards, pair counts, seed, and seal date
 * @returns Built `ScratchSuite`, companion seen-slice leakage report, and generated `ScratchSuitePair` list
 */
export async function buildScratchSealedSuite(options: {
	readonly trainTexts: readonly string[]
	readonly devTexts: readonly string[]
	readonly trainDocuments?: readonly string[]
	readonly devDocuments?: readonly string[]
	readonly trainSubjectKeys?: ReadonlySet<string>
	readonly devSubjectKeys?: ReadonlySet<string>
	readonly trainResults?: readonly RevisionLayoutPairResult[]
	readonly devResults?: readonly RevisionLayoutPairResult[]
	readonly pairsPerLayout?: number
	readonly seenPairs?: number
	readonly seed?: number
	readonly date?: string
}): Promise<ScratchSuiteBuildResult> {
	if (options.trainTexts.length === 0 || options.devTexts.length === 0) {
		throw new InferError(
			'Building the sealed suite requires non-empty trainTexts and devTexts lists.',
			{ code: 'ARGUMENT' },
		)
	}
	const pairsPerLayout = options.pairsPerLayout ?? SCRATCH_SUITE_PAIRS
	const seenCount = options.seenPairs ?? SCRATCH_SUITE_PAIRS
	checkPositiveSafeInteger(pairsPerLayout, 'pairsPerLayout', 1)
	checkPositiveSafeInteger(seenCount, 'seenPairs', 0)
	const seed = options.seed ?? SCRATCH_SEALED_SEED
	const date = options.date ?? SCRATCH_PROVENANCE_DATE
	const rung1 = SCRATCH_RUNGS[0]
	if (rung1 === undefined) {
		throw new InferError('Missing rung 1 specification in SCRATCH_RUNGS.', { code: 'ARGUMENT' })
	}

	const bundle = createExtractionReasonBundle()
	const random = seededRandom(seed)
	const narrator = buildRevisionFillerNarrator()
	const usedSubjectKeys = new Set<string>([
		...(options.trainSubjectKeys ?? []),
		...(options.devSubjectKeys ?? []),
	])
	for (const entry of options.trainResults ?? []) {
		usedSubjectKeys.add(buildScratchSubjectKey(entry))
	}
	for (const entry of options.devResults ?? []) {
		usedSubjectKeys.add(buildScratchSubjectKey(entry))
	}

	const cursor = { offset: 0 }
	const unseenPairs: ScratchSuitePair[] = []
	const unseenTexts: string[] = []
	const unseenDocuments: string[] = []
	const unseenResults: RevisionLayoutPairResult[] = []

	for (let layoutIdx = 0; layoutIdx < SCRATCH_SEALED_LAYOUTS.length; layoutIdx += 1) {
		const layout = SCRATCH_SEALED_LAYOUTS[layoutIdx]
		if (layout === undefined) continue
		for (let cell = 0; cell < pairsPerLayout; cell += 1) {
			const domainIndex = cell % EXTRACTION_DOMAINS.length
			const domain = EXTRACTION_DOMAINS[domainIndex]
			if (domain === undefined) {
				throw new InferError(`Missing extraction domain at index ${domainIndex}.`, {
					code: 'ARGUMENT',
				})
			}
			const round = Math.floor(cell / EXTRACTION_DOMAINS.length)
			const kind: RevisionPlanKind =
				(layoutIdx + domainIndex + round) % 2 === 0 ? 'commit' : 'abstain'
			const polarity: RevisionPolarity =
				(Math.floor(layoutIdx / 2) + domainIndex + Math.floor(round / 2)) % 2 === 0
					? 'met'
					: 'unmet'
			const accepted = { done: false }
			for (let retry = 0; retry < SCRATCH_SUITE_RETRY_LIMIT; retry += 1) {
				const planIndex = SCRATCH_SEALED_SERIAL_OFFSET + cursor.offset
				cursor.offset += 1
				const plan: RevisionLayoutPlan = Object.freeze({
					split: 'holdout',
					layout: 'L01',
					domain,
					kind,
					cell,
					tier: 'short',
					index: planIndex,
					spin: planIndex,
					polarity,
					span: 'adjacent',
				})
				const result = await buildScratchSealedPair({
					plan,
					layout,
					reason: bundle.reason,
					definitions: bundle.definitions,
					narrator,
					random,
				})
				const subjectKey = buildScratchSubjectKey(result)
				if (usedSubjectKeys.has(subjectKey)) {
					continue
				}
				usedSubjectKeys.add(subjectKey)
				const pairRecord = await buildSuitePairRecord(result, layout, 'unseen', date)
				unseenPairs.push(pairRecord)
				unseenTexts.push(pairRecord.text)
				unseenDocuments.push(...pairRecord.documents)
				unseenResults.push(result)
				accepted.done = true
				break
			}
			if (!accepted.done) {
				throw new InferError(
					`Unable to draw non-colliding sealed pair for ${layout}:${domain} after ${SCRATCH_SUITE_RETRY_LIMIT} attempts.`,
					{ code: 'FORMAT' },
				)
			}
		}
	}

	const seenPairs: ScratchSuitePair[] = []
	const seenTexts: string[] = []
	const seenDocuments: string[] = []
	const seenResults: RevisionLayoutPairResult[] = []

	for (let index = 0; index < seenCount; index += 1) {
		const domainIndex = index % EXTRACTION_DOMAINS.length
		const layoutIdx =
			Math.floor(index / EXTRACTION_DOMAINS.length) % SCRATCH_TIER1_TRAIN_LAYOUTS.length
		const layout = SCRATCH_TIER1_TRAIN_LAYOUTS[layoutIdx]
		const domain = EXTRACTION_DOMAINS[domainIndex]
		if (layout === undefined || domain === undefined) {
			throw new InferError(`Invalid seen-slice cell (${layoutIdx}, ${domainIndex}).`, {
				code: 'ARGUMENT',
			})
		}
		const round = Math.floor(
			index / (SCRATCH_TIER1_TRAIN_LAYOUTS.length * EXTRACTION_DOMAINS.length),
		)
		const kind: RevisionPlanKind =
			(layoutIdx + domainIndex + round) % 2 === 0 ? 'commit' : 'abstain'
		const polarity: RevisionPolarity =
			(Math.floor(layoutIdx / 2) + domainIndex + Math.floor(round / 2)) % 2 === 0 ? 'met' : 'unmet'
		const accepted = { done: false }
		for (let retry = 0; retry < SCRATCH_SUITE_RETRY_LIMIT; retry += 1) {
			const planIndex = SCRATCH_SEALED_SERIAL_OFFSET + cursor.offset
			cursor.offset += 1
			const plan: RevisionLayoutPlan = Object.freeze({
				split: 'holdout',
				layout,
				domain,
				kind,
				cell: index,
				tier: 'short',
				index: planIndex,
				spin: planIndex,
				polarity,
				span: 'adjacent',
			})
			const result = await buildRevisionLayoutPair(
				plan,
				bundle.reason,
				bundle.definitions,
				narrator,
				random,
			)
			const subjectKey = buildScratchSubjectKey(result)
			if (usedSubjectKeys.has(subjectKey)) {
				continue
			}
			usedSubjectKeys.add(subjectKey)
			const pairRecord = await buildSuitePairRecord(result, layout, 'seen', date)
			seenPairs.push(pairRecord)
			seenTexts.push(pairRecord.text)
			seenDocuments.push(...pairRecord.documents)
			seenResults.push(result)
			accepted.done = true
			break
		}
		if (!accepted.done) {
			throw new InferError(
				`Unable to draw non-colliding seen-slice pair for ${layout}:${domain} after ${SCRATCH_SUITE_RETRY_LIMIT} attempts.`,
				{ code: 'FORMAT' },
			)
		}
	}

	const combinedTrainDevTexts = [...options.trainTexts, ...options.devTexts]
	const combinedTrainDevDocuments =
		options.trainDocuments !== undefined && options.devDocuments !== undefined
			? [...options.trainDocuments, ...options.devDocuments]
			: undefined
	const combinedTrainDevResults =
		options.trainResults !== undefined || options.devResults !== undefined
			? [...(options.trainResults ?? []), ...(options.devResults ?? [])]
			: undefined

	const unseenLeakage = checkScratchShardLeakage(combinedTrainDevTexts, unseenTexts, 'unseen', {
		...(combinedTrainDevDocuments === undefined
			? {}
			: { trainDocuments: combinedTrainDevDocuments }),
		targetDocuments: unseenDocuments,
		...(combinedTrainDevResults === undefined ? {} : { trainResults: combinedTrainDevResults }),
		targetResults: unseenResults,
	})

	const seenLeakage: ScratchLeakageResult =
		seenTexts.length === 0
			? Object.freeze({ slice: 'seen', clean: true, exact: 0, overlap8: 0, overlap13: 0 })
			: checkScratchShardLeakage(combinedTrainDevTexts, seenTexts, 'seen', {
					...(combinedTrainDevDocuments === undefined
						? {}
						: { trainDocuments: combinedTrainDevDocuments }),
					targetDocuments: seenDocuments,
					...(combinedTrainDevResults === undefined
						? {}
						: { trainResults: combinedTrainDevResults }),
					targetResults: seenResults,
				})

	const allPairs = Object.freeze([...unseenPairs, ...seenPairs])
	const pairDigests = allPairs.map((pair) => pair.provenance.digest)
	const suiteDigest = await digestBytes(UTF8_ENCODER.encode(JSON.stringify(pairDigests)))
	const distinctLayouts = Object.freeze([...new Set(allPairs.map((pair) => pair.layout))])
	const suite: ScratchSuite = Object.freeze({
		digest: suiteDigest,
		rung: rung1.rung,
		layouts: distinctLayouts,
		pairs: allPairs.length,
		date,
		overlap: Object.freeze({
			split: 'unseen',
			exact: unseenLeakage.exact,
			windows: Object.freeze({
				[SCRATCH_OVERLAP_WINDOWS[0]]: unseenLeakage.overlap8,
				[SCRATCH_OVERLAP_WINDOWS[1]]: unseenLeakage.overlap13,
			}),
		}),
	})

	return Object.freeze({
		suite,
		seenLeakage,
		pairs: allPairs,
	})
}

/**
 * Appends one sealed-suite read to the look ledger while enforcing `SCRATCH_SEEDS` membership, per-`(suite, lineage)` `SCRATCH_LOOK_LIMIT` (`2`), unique `(suite, seal)` reads, and refusing descendant reads of ancestor-read suites.
 *
 * @param ledger - Existing ordered look ledger entries
 * @param look - New look record to append
 * @returns Frozen updated look ledger
 */
export function appendScratchLook(
	ledger: readonly ScratchLook[],
	look: ScratchLook,
): readonly ScratchLook[] {
	if (!isString(look.suite) || look.suite.trim().length === 0) {
		throw new InferError('Look suite digest must be a non-empty string.', { code: 'ARGUMENT' })
	}
	if (!isString(look.seal) || look.seal.trim().length === 0) {
		throw new InferError('Look seal digest must be a non-empty string.', { code: 'ARGUMENT' })
	}
	if (!isString(look.date) || look.date.trim().length === 0) {
		throw new InferError('Look date must be a non-empty string.', { code: 'ARGUMENT' })
	}
	checkPositiveSafeInteger(look.rung, 'look.rung', 1)
	checkPositiveSafeInteger(look.lineage, 'look.lineage', 1)
	if (!SCRATCH_SEEDS.some((seed) => seed === look.lineage)) {
		throw new InferError(
			`Look lineage ${look.lineage} is outside SCRATCH_SEEDS (${SCRATCH_SEEDS.join(', ')}).`,
			{
				code: 'ARGUMENT',
				context: { lineage: look.lineage, seeds: SCRATCH_SEEDS },
			},
		)
	}

	const priorOnSuite = ledger.filter((entry) => entry.suite === look.suite)
	const priorOnLineage = priorOnSuite.filter((entry) => entry.lineage === look.lineage)
	if (priorOnLineage.length >= SCRATCH_LOOK_LIMIT) {
		throw new InferError(
			`Look limit ${SCRATCH_LOOK_LIMIT} reached for suite "${look.suite}" and lineage ${look.lineage} (${priorOnLineage.length} prior looks).`,
			{
				code: 'ARGUMENT',
				context: {
					suite: look.suite,
					lineage: look.lineage,
					count: priorOnLineage.length,
					limit: SCRATCH_LOOK_LIMIT,
				},
			},
		)
	}
	if (priorOnSuite.some((entry) => entry.seal === look.seal)) {
		throw new InferError(`Seal "${look.seal}" already read suite "${look.suite}".`, {
			code: 'ARGUMENT',
			context: { suite: look.suite, seal: look.seal },
		})
	}
	if (priorOnSuite.some((entry) => entry.rung < look.rung)) {
		throw new InferError(
			`Descendant rung ${look.rung} cannot reuse suite "${look.suite}" previously read by an ancestor rung.`,
			{
				code: 'ARGUMENT',
				context: { suite: look.suite, rung: look.rung },
			},
		)
	}

	return Object.freeze([...ledger, Object.freeze({ ...look })])
}

function extractCounterfactualJsonLine(rawCompletion: string): string {
	const lines = rawCompletion
		.trim()
		.split(/\r?\n/u)
		.map((line) => line.trim())
		.filter((line) => line.length > 0)
	const jsonLine = lines.find((line) => !/^Check:/u.test(line))
	if (jsonLine !== undefined && jsonLine.startsWith('{')) {
		return jsonLine
	}
	return lines[0] ?? ''
}

/**
 * Probes counterfactual numeric edit sensitivity, canary recall, and longest shared word n-gram memorization against `trainTexts`.
 *
 * @param options - Loaded backbone, tokenizer, counterfactual examples, canaries, train texts, and optional precomputed completions
 * @returns Measured `ScratchMemorizationResult` summary
 */
export async function probeScratchMemorization(options: {
	readonly backbone: BackboneInterface
	readonly tokenizer: TokenizerInterface
	readonly examples: ReadonlyArray<{ readonly prompt: string; readonly goldJsonLine: string }>
	readonly canaries: readonly string[]
	readonly trainTexts: readonly string[]
	readonly candidateCompletions?: readonly string[]
}): Promise<ScratchMemorizationResult> {
	const { backbone, tokenizer, examples, canaries, trainTexts, candidateCompletions } = options
	if (candidateCompletions !== undefined) {
		const validLength =
			candidateCompletions.length === examples.length ||
			candidateCompletions.length === examples.length + canaries.length
		if (!validLength) {
			throw new InferError(
				`Expected ${examples.length} or ${examples.length + canaries.length} candidateCompletions, received ${candidateCompletions.length}.`,
				{
					code: 'ARGUMENT',
					context: {
						candidateCompletions: candidateCompletions.length,
						examples: examples.length,
						canaries: canaries.length,
					},
				},
			)
		}
	}

	const stats = { counterfactualExact: 0, canaryExact: 0 }
	const completions: string[] = []

	for (let index = 0; index < examples.length; index += 1) {
		const example = examples[index]
		if (example === undefined) continue
		const rawCompletion =
			candidateCompletions !== undefined
				? (candidateCompletions[index] ?? '')
				: await greedyDecodeCompletion(
						backbone,
						tokenizer,
						tokenizer.encode(example.prompt),
						Math.max(96, tokenizer.encode(example.goldJsonLine).length + 48),
						false,
					)
		completions.push(rawCompletion)
		if (extractCounterfactualJsonLine(rawCompletion) === example.goldJsonLine.trim()) {
			stats.counterfactualExact += 1
		}
	}

	const hasSeparateCanaryCompletions =
		candidateCompletions !== undefined &&
		candidateCompletions.length === examples.length + canaries.length

	for (let index = 0; index < canaries.length; index += 1) {
		const canary = canaries[index]
		if (canary === undefined) continue
		if (candidateCompletions !== undefined) {
			if (hasSeparateCanaryCompletions) {
				const canaryCompletion = candidateCompletions[examples.length + index] ?? ''
				completions.push(canaryCompletion)
				if (canaryCompletion.trim() === canary.trim() || canaryCompletion.includes(canary)) {
					stats.canaryExact += 1
				}
			} else if (completions.some((entry) => entry.includes(canary))) {
				stats.canaryExact += 1
			}
			continue
		}
		const canaryIds = tokenizer.encode(canary)
		if (canaryIds.length < 2) {
			continue
		}
		const splitPoint = Math.max(1, Math.floor(canaryIds.length / 2))
		const prefixIds = canaryIds.slice(0, splitPoint)
		const expectedTail = tokenizer.decode(canaryIds.slice(splitPoint))
		const decodedTail = await greedyDecodeCompletion(
			backbone,
			tokenizer,
			prefixIds,
			canaryIds.length - splitPoint,
			false,
		)
		completions.push(decodedTail)
		if (
			expectedTail.length > 0 &&
			(decodedTail === expectedTail || decodedTail.includes(expectedTail))
		) {
			stats.canaryExact += 1
		}
	}

	const longestSharedNgram = computeLongestSharedWordNgram(completions, trainTexts)
	return Object.freeze({
		counterfactualExact: stats.counterfactualExact,
		counterfactualTotal: examples.length,
		canaryExact: stats.canaryExact,
		canaryTotal: canaries.length,
		longestSharedNgram,
	})
}
