// The consumer-side guides-parity entry runs `@orkestrel/guide` against this repository's own
// `guides/README.md` manifest. The constants that follow are this package's own, as is the
// executed section that closes the file.

import type { JudgeQuestion } from '@orkestrel/agent'
import { writeFileSync } from 'node:fs'
import { basename, join } from 'node:path'
import { GuideCommand } from '@orkestrel/guide/server'
import { readInventory } from '@orkestrel/test/server'
import { createVitest } from 'vitest/node'

/** Every fence language this package's guides are allowed to use. */
const FENCE_LANGUAGES = Object.freeze(['ts'])
/** The fence language whose blocks count as worked examples. */
const EXAMPLE_LANGUAGE = 'ts'
/** The one guide this package sources, whose tagline the README pitch equals. */
const GUIDE_SPEC = 'guides/train.md'
/** The package identity that binds its manifest, module map, and README pitch. */
const PACKAGE_NAME = '@orkestrel/train'
/** Each import specifier this package's own guides may resolve against, per published face. */
const MODULES = Object.freeze({
	[PACKAGE_NAME]: 'src/core',
	'@src/core': 'src/core',
	[`${PACKAGE_NAME}/server`]: 'src/server',
	'@src/server': 'src/server',
	[`${PACKAGE_NAME}/browser`]: 'src/browser',
	'@src/browser': 'src/browser',
})
/** Holds the question the flagship fence fits a head for, which the later fences reuse. */
const REFUND: JudgeQuestion = Object.freeze({
	form: 'noul',
	instructions: 'Does the customer ask for money back?',
	criteria: { true: 'A refund is asked for.', false: 'No refund is asked for.' },
})
/** Holds the states of the flagship rows by category, as the flagship fence lists them. */
const TEXTS = Object.freeze({
	refund: ['refund me', 'money back', 'return it', 'pay me back', 'my refund', 'refund now'],
	chatter: ['hello', 'nice day', 'thanks', 'how are you', 'good night'],
	fact: ['it is blue', 'it is big', 'ships today', 'costs ten', 'size m'],
})
/** Holds the flagship rows, built as the flagship fence builds them. */
const ROWS = Object.entries(TEXTS).flatMap(([label, states]) =>
	states.map((text) => ({ state: `user: ${text}`, label })),
)
/** Holds the flagship rows as the NDJSON text a row file or a page file carries. */
const ROWS_TEXT = ROWS.map((row) => JSON.stringify(row)).join('\n')
/** Lists the fence lines whose claims the executed cases assert, so a fence that drops one fails. */
const FENCE_LINES: readonly string[] = Object.freeze([
	"result.record.labels // ['true', 'false']",
	'result.labels.map((reading) => reading.rows) // [6, 10]',
	"answer.answers.refund?.form // 'noul'",
	'answer.model === `infer:',
	'refunds?.table.at(-1)?.caught === refunds?.rows // true',
	"sorted.record.labels // ['refund', 'chatter', 'fact']",
	'sorted.selection.map((reading) => reading.penalty) // [0.0001, 0.001, 0.01, 0.1, 1]',
	"isInferError(refusal) && refusal.context // { label: 'true', rows: 6, folds: 7 }",
	"rows // [{ state: 'user: refund me', label: 'refund' }]",
	"isInferError(refused) && refused.code // 'FORMAT'",
	"reviewed.rows[0] // { state: 'user: refund me', label: 'true' }",
	'reviewed.refusals // 0',
	'retrained.labels.map((reading) => reading.rows) // [6, 10]',
	"checked.answers.refund?.form // 'noul'",
	'basename(path) === `',
	'file.name === `',
	'parallel.bytes.join() === result.bytes.join() // true',
	'heads[1]?.matrix.join() === expected[1]?.matrix.join() // true',
	'wagered.rejected // true',
	'isFlipWager(wagered) // true',
	'isFlipWagerOptions({ rate: FLIP_WAGER_RATE, alpha: FLIP_WAGER_ALPHA, batch: FLIP_WAGER_BATCH }) // true',
	'resolveFlipWagerOptions({ batch: 4 }).batch // 4',
	"checkAdapterScaleEvaluation({ predictions: ['met'], score: 1 }, 1, 0.5).predictions // ['met']",
	'early.candidates.every((candidate) => candidate.wager !== undefined) // true',
	'isRowProvenance(localProvenance) // true',
	'isProvenanceEntry({ index: 0, provenance: localProvenance }) // true',
	"extractNormalizedWords('Margin grew 12.5%!') // ['margin', 'grew', '12', '5']",
	'signature.length // 64',
	'admitted.paired // 2',
	'deduplicated.exact // 1',
	'deduplicated.rows.length // 1',
	'overlap.clean // true',
	'bootstrap.delta // 0.75',
	'corrected.promotions // 1',
	'isShortcutRow(shortcutRow) // true',
	'isShortcutOptions(shortcutConfig) // true',
	'isThinkCompletionInput(thinkInput) // true',
	"isGroundedRecordReason('ungrounded') // true",
	'isGroundedRecordInput(groundInput) // true',
	'isCorpusSplit(holdoutSplit) // true',
	"extractShortcutFeatures('Draft 11.2 m.').includes('draft') // true",
	'resolveShortcutOptions(shortcutConfig).ceiling // 0.65',
	"completion.includes('\\n</think>\\n') // true",
	'matchesNumberMultiset([138, 11.2], [11.2, 138], GROUNDED_TOLERANCE) // true',
	'scanGroundedRecord(groundInput).valid // true',
	'shortcutGate.passed // true',
	'corpus.clean // true',
])

await new GuideCommand({
	root: new URL('../', import.meta.url),
	patterns: ['src/**/*.ts', 'tests/**/*.ts', 'guides/*.md', '*.md', 'package.json'],
	modules: MODULES,
	languages: FENCE_LANGUAGES,
	language: EXAMPLE_LANGUAGE,
	reader: readInventory,
	runner: createVitest,
}).execute(async ({ files, report, rows: entries }) => {
	const { isRecord, parseJSON } = await import('@orkestrel/contract')
	const { computeSymbolKey, findMissingSymbols } = await import('@orkestrel/guide')
	const { captureError, createRecorder, requireValue } = await import('@orkestrel/test')
	const { createScratch } = await import('@orkestrel/test/server')
	const {
		createBackbone,
		createHead,
		createInferJudge,
		createSerialExecutor,
		createThreadExecutor,
		digestBytes,
		isInferError,
		MemorySource,
	} = await import('@orkestrel/infer')
	const { createFileSource, createNodeThreadHost } = await import('@orkestrel/infer/server')
	const { createConversation } = await import('@orkestrel/agent')
	const {
		admitCorpus,
		admitProvenanceRows,
		advanceFlipWager,
		BOOTSTRAP_CONFIDENCE,
		BOOTSTRAP_PERMUTATIONS,
		BOOTSTRAP_RESAMPLES,
		BOOTSTRAP_SEED,
		calibrateAdapter,
		checkAdapterScaleEvaluation,
		collectJudgmentRows,
		computeMinHashSignature,
		computePairedBootstrap,
		computeShortcutAudit,
		CORRECTION_SEED,
		CORPUS_WINDOWS,
		deduplicateFinetuneRows,
		executeCheckedCorrection,
		extractNormalizedWords,
		extractShortcutFeatures,
		FLIP_WAGER_ALPHA,
		FLIP_WAGER_BATCH,
		FLIP_WAGER_RATE,
		FLIP_WAGER_START,
		GROUNDED_RECORD_FLAG,
		GROUNDED_TOLERANCE,
		isBootstrapOptions,
		isCorpusSplit,
		isCorrectionCandidate,
		isCorrectionPrompt,
		isFlipWager,
		isFlipWagerOptions,
		isGroundedRecordInput,
		isGroundedRecordReason,
		isMinHashOptions,
		isProvenanceEntry,
		isRowProvenance,
		isShortcutOptions,
		isShortcutRow,
		isThinkCompletionInput,
		matchesNumberMultiset,
		MINHASH_BANDS,
		MINHASH_PERMUTATIONS,
		MINHASH_SEED,
		MINHASH_SHINGLE,
		MINHASH_THRESHOLD,
		OVERLAP_WINDOW,
		readTrainerRows,
		renderThinkCompletion,
		resolveFlipWagerOptions,
		resolveShortcutOptions,
		scanGroundedRecord,
		scanSealedOverlap,
		selectPenalty,
		SerialFitter,
		SHORTCUT_CEILING,
		ThreadFitter,
		Trainer,
	} = await import('@src/core')
	const { readRowFile, writeHeadFile } = await import('@src/server')
	const { buildHeadFile, readRowStream } = await import('@src/browser')
	const { buildSampleAdapter, buildTinyBase, createTableBackbone, TINY_ARCHITECTURE } =
		await import('./setup.js')
	const { describe, expect, it } = await import('vitest')
	const manifest = parseJSON(requireValue(files['package.json'], 'Missing inventory: package.json'))
	if (!isRecord(manifest)) throw new Error('Invalid package manifest: package.json')
	const guideText = requireValue(files[GUIDE_SPEC], `Missing file: ${GUIDE_SPEC}`)
	const BASE_BYTES = buildTinyBase()

	it('lists at least one guide in the manifest', () => {
		expect(report.input).toEqual([])
		expect(entries.length).toBeGreaterThan(0)
		expect(entries.map((row) => row.entry.spec)).toContain(GUIDE_SPEC)
	})

	it('opens the README with the guide tagline', () => {
		expect(manifest.name).toBe(PACKAGE_NAME)
		expect(report.pitch).toEqual([])
	})

	describe.for(entries)('$entry.concept', ({ entry, guide, source }) => {
		it('uses only listed fence languages', () => {
			expect(report.fences.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('extracts a non-empty documented surface', () => {
			expect(guide.surface().length).toBeGreaterThan(0)
		})

		it('carries a summary for every documented and declared symbol', () => {
			expect(guide.surface().filter((symbol) => symbol.summary === undefined)).toEqual([])
			expect(source.surface().filter((symbol) => symbol.summary === undefined)).toEqual([])
		})

		it('re-exports every direct declaration', () => {
			expect(findMissingSymbols(source.exports(), source.surface())).toEqual([])
		})

		it('re-exports only direct declarations', () => {
			expect(findMissingSymbols(source.surface(), source.exports())).toEqual([])
		})

		it('documents every barrel export', () => {
			expect(findMissingSymbols(source.surface(), guide.surface())).toEqual([])
		})

		it('documents only barrel exports', () => {
			expect(findMissingSymbols(guide.surface(), source.surface())).toEqual([])
		})

		it('exposes no hidden module-scope declarations', () => {
			expect(source.hidden().map(computeSymbolKey)).toEqual([])
		})

		it('documents a populated method group', () => {
			expect(report.sections.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('keeps behavioral interfaces and implementing classes in parity', () => {
			expect(report.methods.filter((finding) => finding.spec === entry.spec)).toEqual([])
			expect(report.declarations.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('keeps every compared summary and signature equal to its source', () => {
			expect(report.drift.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('documents an example for every Surface function', () => {
			expect(report.examples.fences.filter((finding) => finding.spec === entry.spec)).toEqual([])
			expect(report.examples.functions.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('documents an example for every method', () => {
			expect(report.examples.methods.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('imports only real exports in every ```ts fence', () => {
			expect(report.imports.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('resolves every relative link', () => {
			expect(report.links.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})

		it('links only to test files that exist', () => {
			expect(report.tests.filter((finding) => finding.spec === entry.spec)).toEqual([])
		})
	})

	// The executed half. Every preceding check reads a name from guide or source text; these cases
	// run the guide's fences over the tiny base the source proofs build and assert what each fence's
	// comments claim. A byte array, a path, or a file the guide names takes a fixture value.
	describe('flagship fences', () => {
		it('carries the fence lines the transcriptions copy', () => {
			for (const line of FENCE_LINES) expect(guideText).toContain(line)
		})

		it('runs the flip wager fence and a wagered calibration', async () => {
			const wagered = advanceFlipWager(FLIP_WAGER_START, true)
			expect(wagered.rejected).toBe(true)
			expect(isFlipWager(wagered)).toBe(true)
			expect(
				isFlipWagerOptions({
					rate: FLIP_WAGER_RATE,
					alpha: FLIP_WAGER_ALPHA,
					batch: FLIP_WAGER_BATCH,
				}),
			).toBe(true)
			expect(resolveFlipWagerOptions({ batch: 4 }).batch).toBe(4)
			expect(
				checkAdapterScaleEvaluation({ predictions: ['met'], score: 1 }, 1, 0.5).predictions,
			).toEqual(['met'])
			const adapter = buildSampleAdapter(TINY_ARCHITECTURE, {
				rank: 2,
				alpha: 4,
				targets: ['attn_q'],
			})
			const early = await calibrateAdapter({
				adapter,
				rows: ROWS,
				folds: 3,
				wager: { batch: 4 },
				evaluate: (_scaled, held) => ({ predictions: held.map((row) => row.label) }),
			})
			expect(early.candidates.every((candidate) => candidate.wager !== undefined)).toBe(true)
		})

		it('runs the cleaning, overlap, paired bootstrap, and checked self-correction fence', async () => {
			const localProvenance = {
				source: 'finqa-local',
				licence: 'CC-BY-4.0',
				generator: 'orkestrel-reason-local',
				date: '2026-12-03',
				digest: 'a'.repeat(64),
			}
			expect(isRowProvenance(localProvenance)).toBe(true)
			expect(isProvenanceEntry({ index: 0, provenance: localProvenance })).toBe(true)
			expect(
				isMinHashOptions({
					shingle: MINHASH_SHINGLE,
					permutations: MINHASH_PERMUTATIONS,
					seed: MINHASH_SEED,
				}),
			).toBe(true)
			expect(
				isBootstrapOptions({
					resamples: BOOTSTRAP_RESAMPLES,
					confidence: BOOTSTRAP_CONFIDENCE,
					permutations: BOOTSTRAP_PERMUTATIONS,
					seed: BOOTSTRAP_SEED,
				}),
			).toBe(true)
			expect(
				isCorrectionPrompt({ prompt: 'user: Add 2 and 3.\nassistant: ', group: 'case-1' }),
			).toBe(true)
			expect(isCorrectionCandidate({ index: 0, completion: '5' })).toBe(true)

			expect(extractNormalizedWords('Margin grew 12.5%!')).toStrictEqual([
				'margin',
				'grew',
				'12',
				'5',
			])
			const signature = computeMinHashSignature('Margin grew 12.5% in FY2024.')
			expect(signature.length).toBe(64)

			const admitted = admitProvenanceRows(
				[
					{ prompt: 'user: Compute margin.\nassistant: ', completion: '12.5%', group: 'filing-1' },
					{ prompt: 'USER: COMPUTE MARGIN!\nASSISTANT: ', completion: '12.5%', group: 'filing-1' },
				],
				`${JSON.stringify({ index: 0, provenance: localProvenance })}\n${JSON.stringify({ index: 1, provenance: localProvenance })}\n`,
			)
			expect(admitted.paired).toBe(2)
			const deduplicated = deduplicateFinetuneRows(admitted.rows, {
				bands: MINHASH_BANDS,
				threshold: MINHASH_THRESHOLD,
			})
			expect(deduplicated.exact).toBe(1)
			expect(deduplicated.rows.length).toBe(1)

			const overlap = scanSealedOverlap(
				[
					'fourteen distinct clean words appear inside this training example row with zero overlap here',
				],
				[
					'fourteen separate sealed words live inside a held confirmation document set for evaluation here',
				],
				OVERLAP_WINDOW,
			)
			expect(overlap.clean).toBe(true)

			const bootstrap = computePairedBootstrap([0, 0, 1, 0], [1, 1, 1, 1], {
				groups: ['g1', 'g2', 'g3', 'g4'],
				resamples: 200,
				permutations: 200,
				seed: 0,
			})
			expect(bootstrap.delta).toBe(0.75)

			const pinnedBase = 'f'.repeat(64)
			const corrected = await executeCheckedCorrection({
				base: pinnedBase,
				initial: 'base',
				anchors: deduplicated.rows,
				prompts: [{ prompt: 'user: Add 2 and 3.\nassistant: ', group: 'case-1' }],
				provenance: localProvenance,
				rounds: 1,
				seed: CORRECTION_SEED,
				sample: () => [{ index: 0, completion: '5' }],
				check: (candidate) => candidate.completion === '5',
				fit: (_rows, base) => ({ model: 'round-1', base }),
				keep: { expected: ['ok', 'ok'], baseline: ['ok', 'ok'], predict: () => ['ok', 'ok'] },
				unseen: { baseline: 0.5, score: () => 0.8 },
			})
			expect(corrected.promotions).toBe(1)
		})

		it('runs the shortcut audit, think-trace, numeric grounding, and corpus admission fence', () => {
			const localProvenance = {
				source: 'finqa-local',
				licence: 'CC-BY-4.0',
				generator: 'orkestrel-reason-local',
				date: '2026-12-03',
				digest: 'a'.repeat(64),
			}
			const shortcutRow = { text: 'Morning log holds 11.2 m.', positive: false, group: 'clean' }
			const shortcutConfig = { ceiling: SHORTCUT_CEILING }
			const thinkInput = { trace: ['conflict: none'], answer: '{"abstain":false,"draft":11.2}' }
			const groundInput = {
				candidate: { [GROUNDED_RECORD_FLAG]: false, draft: 11.2 },
				source: [11.2],
				fields: ['draft'],
			}
			const holdoutSplit = {
				name: 'seen',
				texts: ['Berth memo states 9.4 m.'],
				examples: [shortcutRow],
			}

			expect(isShortcutRow(shortcutRow)).toBe(true)
			expect(isShortcutOptions(shortcutConfig)).toBe(true)
			expect(isThinkCompletionInput(thinkInput)).toBe(true)
			expect(isGroundedRecordReason('ungrounded')).toBe(true)
			expect(isGroundedRecordInput(groundInput)).toBe(true)
			expect(isCorpusSplit(holdoutSplit)).toBe(true)

			expect(extractShortcutFeatures('Draft 11.2 m.').includes('draft')).toBe(true)
			expect(resolveShortcutOptions(shortcutConfig).ceiling).toBe(0.65)
			const completion = renderThinkCompletion(thinkInput)
			expect(completion.includes('\n</think>\n')).toBe(true)
			expect(matchesNumberMultiset([138, 11.2], [11.2, 138], GROUNDED_TOLERANCE)).toBe(true)
			expect(scanGroundedRecord(groundInput).valid).toBe(true)

			const shortcutGate = computeShortcutAudit(
				[
					{ text: 'alpha signal', positive: true, group: 'clean' },
					{ text: 'beta signal', positive: false, group: 'clean' },
				],
				{
					eval: [
						{ text: 'alpha signal', positive: false, group: 'clean' },
						{ text: 'beta signal', positive: true, group: 'clean' },
					],
				},
				shortcutConfig,
			)
			expect(shortcutGate.passed).toBe(true)

			const corpus = admitCorpus({
				rows: [
					{
						prompt: 'user: extract\nassistant: ',
						completion: '{"abstain":false}',
						provenance: localProvenance,
					},
				],
				texts: ['Harbor log reads eleven point two meters safely.'],
				splits: [
					{
						name: 'seen',
						texts: ['Quay memo records nine point four meters.'],
						examples: [shortcutRow],
					},
				],
				examples: [
					{ text: 'alpha signal', positive: true, group: 'clean' },
					{ text: 'beta signal', positive: false, group: 'clean' },
				],
				windows: CORPUS_WINDOWS,
				shortcut: shortcutConfig,
			})
			expect(corpus.clean).toBe(true)
		})

		it('runs the flagship fence and the fences that continue it', async () => {
			const refund: JudgeQuestion = {
				form: 'noul',
				instructions: 'Does the customer ask for money back?',
				criteria: { true: 'A refund is asked for.', false: 'No refund is asked for.' },
			}
			const texts = {
				refund: ['refund me', 'money back', 'return it', 'pay me back', 'my refund', 'refund now'],
				chatter: ['hello', 'nice day', 'thanks', 'how are you', 'good night'],
				fact: ['it is blue', 'it is big', 'ships today', 'costs ten', 'size m'],
			}
			const rows = Object.entries(texts).flatMap(([label, states]) =>
				states.map((text) => ({ state: `user: ${text}`, label })),
			)
			expect([refund, rows]).toStrictEqual([REFUND, ROWS])

			const backbone = await createBackbone(new MemorySource(BASE_BYTES), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const trainer = new Trainer({
					backbone,
					depth: 2,
					question: refund,
					target: 'refund',
					folds: 3,
				})
				const result = await trainer.execute(rows)
				expect(result.record.labels).toStrictEqual(['true', 'false'])
				expect(result.labels.map((reading) => reading.rows)).toStrictEqual([6, 10])

				const head = await createHead(new MemorySource(result.bytes), { backbone })
				const judge = createInferJudge({ backbone, heads: [head] })
				const state = 'user: refund me'
				const answer = await judge.ask(
					{ state, questions: { refund } },
					AbortSignal.timeout(10_000),
				)
				expect(answer.answers.refund?.form).toBe('noul')
				expect(answer.model).toBe(`infer:${backbone.digest}+${head.digest}`)

				const [refunds] = result.labels
				expect(refunds?.rows).toBe(6)
				expect(refunds?.table.at(-1)?.caught).toBe(refunds?.rows)
				const cutoff = refunds?.table.findLast((point) => point.mistaken === 0)?.cutoff
				const chosen = refunds?.table.find((point) => point.cutoff === cutoff)
				expect(chosen?.mistaken ?? 0).toBe(0)
				const metrics = ['auc', 'accuracy', 'penalty', 'rows', 'held', 'folds', 'repeats']
				expect(Object.keys(result.record.metrics)).toStrictEqual(metrics)

				const topic: JudgeQuestion = {
					form: 'choice',
					instructions: 'What does the customer write about?',
					criteria: {
						refund: 'Money back.',
						chatter: 'Small talk.',
						fact: 'A fact about the order.',
					},
				}
				const sorter = new Trainer({ backbone, depth: 2, question: topic, folds: 3 })
				const sorted = await sorter.execute(rows)
				expect(sorted.record.labels).toStrictEqual(['refund', 'chatter', 'fact'])
				const grid = [0.0001, 0.001, 0.01, 0.1, 1]
				expect(sorted.selection.map((reading) => reading.penalty)).toStrictEqual(grid)

				const many = new Trainer({
					backbone,
					depth: 2,
					question: refund,
					target: 'refund',
					folds: 7,
				})
				const refusal = await many.execute(rows).catch((error: unknown) => error)
				expect(isInferError(refusal) && refusal.context).toStrictEqual({
					label: 'true',
					rows: 6,
					folds: 7,
				})

				const snapshots = Object.entries(texts).flatMap(([label, states]) =>
					states.map((text) => {
						const conversation = createConversation()
						const message = conversation.add({ role: 'user', content: text })
						conversation.judgments.add({
							id: 'refund',
							question: refund,
							answer: { form: 'noul', noul: label === 'refund' ? 0.9 : 0.2 },
							model: 'reviewer',
							sources: [message.id],
							state: `user: ${text}`,
						})
						return conversation.snapshot()
					}),
				)
				const judgments = snapshots.flatMap((snapshot) => snapshot.judgments ?? [])
				const reviewed = collectJudgmentRows(judgments, {
					question: refund,
					filter: (judgment) => judgment.model === 'reviewer',
				})
				expect(reviewed.rows[0]).toStrictEqual({ state: 'user: refund me', label: 'true' })
				expect(reviewed.refusals).toBe(0)
				expect(reviewed.ties).toBe(0)
				expect(reviewed.rows.map((row) => row.state)).toStrictEqual(rows.map((row) => row.state))

				const retrainer = new Trainer({ backbone, depth: 2, question: refund, folds: 3 })
				const retrained = await retrainer.execute(reviewed.rows)
				expect(retrained.labels.map((reading) => reading.rows)).toStrictEqual([6, 10])
				const reviewedHead = await createHead(new MemorySource(retrained.bytes), { backbone })
				const reviewer = createInferJudge({ backbone, heads: [reviewedHead] })
				const checked = await reviewer.ask(
					{ state, questions: { refund } },
					AbortSignal.timeout(10_000),
				)
				expect(checked.answers.refund?.form).toBe('noul')
				expect(checked.model).toBe(`infer:${backbone.digest}+${reviewedHead.digest}`)
			} finally {
				await backbone.destroy()
			}
		})

		it('refuses options and rows before it embeds a row', async () => {
			const recorder = createRecorder<readonly [string]>()
			const backbone = createTableBackbone([], { record: recorder.handler })
			const options = { backbone, depth: 2, question: REFUND, target: 'refund' }
			const few = captureError(() => new Trainer({ ...options, folds: 2 }))
			expect(isInferError(few) && few.code).toBe('ARGUMENT')
			const short = new Trainer({ ...options, folds: 7 })
			const shortage = await short.execute(ROWS).catch((error: unknown) => error)
			expect(isInferError(shortage) && shortage.code).toBe('ARGUMENT')
			const sparse = [
				{ state: 'user: hello', label: 'chatter' },
				{ state: 'user: refund me', label: 'refund' },
				{ state: 'user: money back', label: 'refund' },
				{ state: 'user: return it', label: 'refund' },
				{ state: 'user: pay me back', label: 'refund' },
				{ state: 'user: it is blue', label: 'fact' },
				{ state: 'user: size m', label: 'size' },
			]
			const spread = new Trainer({ ...options, folds: 3 })
			const gap = await spread.execute(sparse).catch((error: unknown) => error)
			expect(isInferError(gap) && gap.context).toStrictEqual({ label: 'false', fold: 1 })
			const signal = AbortSignal.abort()
			const cancelled = await spread.execute(ROWS, signal).catch((error: unknown) => error)
			expect(isInferError(cancelled) && cancelled.code).toBe('ABORT')
			expect(recorder.count).toBe(0)
			const tie = [
				{ penalty: 0.01, auc: 0.9 },
				{ penalty: 0.1, auc: 0.9 },
			]
			expect(selectPenalty(tie)).toBe(0.1)
		})

		it('reads a row split across chunks and refuses a record with another member', async () => {
			const rows = await readTrainerRows(['{"state":"user: refund me","lab', 'el":"refund"}\n'])
			expect(rows).toStrictEqual([{ state: 'user: refund me', label: 'refund' }])
			const line = '{"state":"user: hello","label":"chatter","id":7}\n'
			const refused = await readTrainerRows([line]).catch((error: unknown) => error)
			expect(isInferError(refused) && refused.code).toBe('FORMAT')
		})

		it('trains across Node workers and writes the head under its digest', async () => {
			const scratch = createScratch()
			try {
				const BASE_PATH = join(scratch.path, 'base.gguf')
				const ROWS_PATH = join(scratch.path, 'rows.ndjson')
				const HEAD_DIRECTORY = scratch.path
				writeFileSync(BASE_PATH, BASE_BYTES)
				writeFileSync(ROWS_PATH, ROWS_TEXT)
				const refund = REFUND
				const backbone = await createBackbone(await createFileSource(BASE_PATH), {
					executor: createThreadExecutor(createNodeThreadHost()),
					strict: true,
				})
				try {
					const trainer = new Trainer({
						backbone,
						depth: 2,
						question: refund,
						target: 'refund',
						folds: 3,
					})
					const result = await trainer.execute(await readRowFile(ROWS_PATH))
					const path = await writeHeadFile(HEAD_DIRECTORY, result.bytes)
					const head = await createHead(await createFileSource(path), { backbone })
					expect(basename(path)).toBe(`${head.digest}.gguf`)
				} finally {
					await backbone.destroy()
				}
			} finally {
				scratch.destroy()
			}
		})

		it('fits the flagship head across Node workers, byte-identical to the serial fit', async () => {
			const backbone = await createBackbone(new MemorySource(BASE_BYTES), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const refund = REFUND
				const rows = ROWS
				const trainer = new Trainer({
					backbone,
					depth: 2,
					question: refund,
					target: 'refund',
					folds: 3,
				})
				const result = await trainer.execute(rows)
				const threaded = new Trainer({
					backbone,
					depth: 2,
					question: refund,
					target: 'refund',
					folds: 3,
					threads: () => createNodeThreadHost({ size: 4 }),
				})
				const parallel = await threaded.execute(rows)
				expect(parallel.bytes.join() === result.bytes.join()).toBe(true)
				expect(parallel.bytes).toStrictEqual(result.bytes)
			} finally {
				await backbone.destroy()
			}
		})

		it('fits two jobs in turn and across Node workers, head for head', async () => {
			const FEATURES = [
				Float32Array.of(0.5, 1),
				Float32Array.of(-1, 2),
				Float32Array.of(0.25, -0.5),
				Float32Array.of(-2, 1.5),
				Float32Array.of(1, 0),
				Float32Array.of(-0.75, -1),
			]
			const context = { features: FEATURES, labels: [0, 1, 0, 1, 0, 1], classes: 2 }
			const jobs = [
				{ rows: [0, 1, 2, 3], penalty: 0.1 },
				{ rows: [2, 3, 4, 5], penalty: 0.1 },
			]
			const serial = new SerialFitter()
			await serial.start(context)
			const expected = await serial.fit(jobs)
			await serial.destroy()

			const fitter = new ThreadFitter(createNodeThreadHost({ size: 2 }))
			try {
				await fitter.start(context)
				const heads = await fitter.fit(jobs)
				expect(heads[1]?.matrix.join() === expected[1]?.matrix.join()).toBe(true)
				expect(heads[0]?.matrix.join()).not.toBe(heads[1]?.matrix.join())
			} finally {
				await fitter.destroy()
			}
		})

		it('reads rows from a page file and hands the head back as a File', async () => {
			const ROWS_FILE = new File([ROWS_TEXT], 'rows.ndjson')
			const backbone = await createBackbone(new MemorySource(BASE_BYTES), {
				executor: createSerialExecutor(),
				strict: true,
			})
			try {
				const trainer = new Trainer({
					backbone,
					depth: 2,
					question: REFUND,
					target: 'refund',
					folds: 3,
				})
				const uploaded = await readRowStream(ROWS_FILE)
				const fitted = await trainer.execute(uploaded)
				const file = await buildHeadFile(fitted.bytes)
				expect(file.name).toBe(`${await digestBytes(fitted.bytes)}.gguf`)
				expect(uploaded).toStrictEqual(ROWS)
				expect(await readRowStream(new Blob([ROWS_TEXT]).stream())).toStrictEqual(uploaded)
			} finally {
				await backbone.destroy()
			}
		})
	})
})
