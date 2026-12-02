import {
	computeSignature,
	createBackbone,
	createHead,
	createInferJudge,
	createSerialExecutor,
	digestBytes,
	isInferError,
	MemorySource,
} from '@orkestrel/infer'
import { captureError, createRecorder } from '@orkestrel/test'
import {
	assignFolds,
	collectRows,
	computeDatasetDigest,
	computeDistributions,
	computeHeadLogits,
	fitCalibration,
	inferStrata,
	Trainer,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import {
	buildClusterRows,
	buildFlatRows,
	buildTinyBase,
	CHOICE_QUESTION,
	computeColumnMeans,
	createInertHost,
	createTableBackbone,
	fitBaselineHead,
	listTableEntries,
	NOUL_QUESTION,
	PAIR_QUESTION,
	TABLE_DIGEST,
	viewHeadBytes,
} from '../../../setup.js'

const clusters = buildClusterRows(
	[
		['alpha', 8],
		['beta', 8],
		['gamma', 8],
	],
	4,
	0.3,
)
const mixed = buildClusterRows(
	[
		['fact', 10],
		['correction', 6],
		['chatter', 10],
	],
	3,
	0.3,
)
const mixedRows = mixed.map((entry) => entry.row)
const mixedFeatures = mixed.map((entry) => entry.feature)
const mixedLabels = mixedRows.map((row) => (row.label === 'correction' ? 0 : 1))
const binary = { depth: 2, question: NOUL_QUESTION, target: 'correction', folds: 3 }

describe('Trainer', () => {
	describe('execute', () => {
		it('fits a separable three-way problem, ranking every label perfectly', async () => {
			const backbone = createTableBackbone(listTableEntries(clusters))
			const trainer = new Trainer({
				backbone,
				depth: 2,
				question: CHOICE_QUESTION,
				folds: 4,
				penalties: [0.1],
			})
			const result = await trainer.execute(clusters.map((entry) => entry.row))
			const tables = result.labels.map((reading) => reading.table)
			expect(result.record.labels).toStrictEqual(['alpha', 'beta', 'gamma'])
			expect(result.labels.map((reading) => reading.auc)).toStrictEqual([1, 1, 1])
			expect(result.labels.map((reading) => reading.rows)).toStrictEqual([8, 8, 8])
			expect(result.record.metrics['accuracy']).toBe(1)
			expect(result.record.metrics['penalty']).toBe(0.1)
			expect(result.selection).toStrictEqual([])
			expect(tables.every((table) => table.every((cut) => cut.mistaken === 0))).toBe(true)
			expect(tables.map((table) => table.at(-1)?.caught)).toStrictEqual([8, 8, 8])
		})

		it('fits a binary head for one category and records what binds it', async () => {
			const backbone = createTableBackbone(listTableEntries(mixed))
			const result = await new Trainer({ backbone, ...binary, penalties: [0.1] }).execute(mixedRows)
			const { record } = result
			expect(record.labels).toStrictEqual(['true', 'false'])
			expect(result.labels.map((reading) => reading.rows)).toStrictEqual([6, 20])
			expect(result.labels.map((reading) => reading.auc)).toStrictEqual([1, 1])
			expect(Array.from(result.weights.matrix.subarray(3))).toStrictEqual([0, 0, 0])
			expect(result.weights.bias[1]).toBe(0)
			expect(record.base).toBe(TABLE_DIGEST)
			expect([record.depth, record.pooling, record.seed]).toStrictEqual([2, 'mean', 0])
			expect(record.signature).toBe(await computeSignature(NOUL_QUESTION))
			expect(record.dataset).toBe(await computeDatasetDigest(mixedRows))
			expect(record.metrics).toStrictEqual({
				auc: 1,
				accuracy: 1,
				penalty: 0.1,
				rows: 26,
				held: result.held.length,
				folds: 3,
				repeats: 1,
			})
		})

		it('weights each class inversely to its frequency, so one positive in eleven leaves the bias at 0', async () => {
			const rare = buildFlatRows(
				[
					['fact', 30],
					['correction', 3],
				],
				2,
			)
			const backbone = createTableBackbone(listTableEntries(rare))
			const trainer = new Trainer({ backbone, ...binary, penalties: [0.1] })
			const result = await trainer.execute(rare.map((entry) => entry.row))
			expect(Math.abs(result.weights.bias[0] ?? 1)).toBeLessThan(1e-6)
			expect(result.record.calibration.bias[1]).toBeGreaterThan(1)
			expect(result.labels.map((reading) => reading.auc)).toStrictEqual([0.5, 0.5])
			expect(result.labels[0]?.table.at(-1)?.caught).toBe(3)
		})

		it("holds out the first repeat's fold 0, stratified over the rows' own categories", async () => {
			const backbone = createTableBackbone(listTableEntries(mixed))
			const result = await new Trainer({ backbone, ...binary, penalties: [0.1] }).execute(mixedRows)
			const assignment = assignFolds(inferStrata(mixedRows), 3, 0)
			const counts = ['fact', 'correction', 'chatter'].map(
				(label) => result.held.filter((row) => mixedRows[row]?.label === label).length,
			)
			const expected = assignment.flatMap((fold, row) => (fold === 0 ? [row] : []))
			expect(result.held).toStrictEqual(expected)
			expect(counts).toStrictEqual([4, 2, 3])
		})

		it('standardizes on the fitted rows alone and calibrates on the held rows alone', async () => {
			const backbone = createTableBackbone(listTableEntries(mixed))
			const result = await new Trainer({ backbone, ...binary, penalties: [0.1] }).execute(mixedRows)
			const fitted = mixedRows.flatMap((_, row) => (result.held.includes(row) ? [] : [row]))
			const means = computeColumnMeans(collectRows(mixedFeatures, fitted))
			const everything = computeColumnMeans(mixedFeatures)
			const mean = Array.from(result.weights.mean)
			expect(mean.every((value, column) => Math.abs(value - (means[column] ?? 0)) < 1e-6)).toBe(
				true,
			)
			expect(mean.some((value, column) => Math.abs(value - (everything[column] ?? 0)) > 1e-3)).toBe(
				true,
			)
			const [extra = 0] = fitted
			const widened = [...result.held, extra]
			const heldLogits = computeHeadLogits(result.weights, collectRows(mixedFeatures, result.held))
			const wideLogits = computeHeadLogits(result.weights, collectRows(mixedFeatures, widened))
			const heldLabels = collectRows(mixedLabels, result.held)
			const wideLabels = collectRows(mixedLabels, widened)
			expect(result.record.calibration).toStrictEqual(fitCalibration(heldLogits, heldLabels, 2))
			expect(result.record.calibration).not.toStrictEqual(fitCalibration(wideLogits, wideLabels, 2))
		})

		it('reports an operating table by falling cutoff, catching one more row at each point', async () => {
			const backbone = createTableBackbone(listTableEntries(mixed))
			const result = await new Trainer({ backbone, ...binary, penalties: [0.1] }).execute(mixedRows)
			const table = result.labels[0]?.table ?? []
			const pairs = table.slice(1).map((cut, index) => [table[index], cut] as const)
			expect(table.at(-1)).toMatchObject({ caught: 6, mistaken: 0 })
			expect(pairs.every(([before, after]) => (before?.cutoff ?? 0) > after.cutoff)).toBe(true)
			expect(pairs.every(([before, after]) => (before?.caught ?? 0) < after.caught)).toBe(true)
			expect(table.every((cut) => cut.cutoff > 0 && cut.cutoff < 1)).toBe(true)
		})

		it('keeps a binary head and its calibration byte-equal to the one-sum baseline arithmetic', async () => {
			const backbone = createTableBackbone(listTableEntries(mixed))
			const result = await new Trainer({ backbone, ...binary, penalties: [0.1] }).execute(mixedRows)
			const fitted = mixedRows.flatMap((_, row) => (result.held.includes(row) ? [] : [row]))
			const baseline = fitBaselineHead(
				collectRows(mixedFeatures, fitted),
				collectRows(mixedLabels, fitted),
				2,
				0.1,
			)
			const calibration = fitCalibration(
				computeHeadLogits(baseline, collectRows(mixedFeatures, result.held)),
				collectRows(mixedLabels, result.held),
				2,
			)
			expect(fitted.length).toBeGreaterThan(4)
			expect(viewHeadBytes(result.weights, result.record.calibration)).toStrictEqual(
				viewHeadBytes(baseline, calibration),
			)
		})

		it('keeps a three-way head and its calibration byte-equal to the one-sum baseline arithmetic', async () => {
			const backbone = createTableBackbone(listTableEntries(clusters))
			const trainer = new Trainer({
				backbone,
				depth: 2,
				question: CHOICE_QUESTION,
				folds: 4,
				penalties: [0.1],
			})
			const result = await trainer.execute(clusters.map((entry) => entry.row))
			const features = clusters.map((entry) => entry.feature)
			const labels = clusters.map((entry) => result.record.labels.indexOf(entry.row.label))
			const fitted = labels.flatMap((_, row) => (result.held.includes(row) ? [] : [row]))
			const baseline = fitBaselineHead(
				collectRows(features, fitted),
				collectRows(labels, fitted),
				3,
				0.1,
			)
			const calibration = fitCalibration(
				computeHeadLogits(baseline, collectRows(features, result.held)),
				collectRows(labels, result.held),
				3,
			)
			expect(labels.every((label) => label >= 0)).toBe(true)
			expect(viewHeadBytes(result.weights, result.record.calibration)).toStrictEqual(
				viewHeadBytes(baseline, calibration),
			)
		})

		it('chooses the stronger of two penalties that rank the fitted rows alike', async () => {
			const backbone = createTableBackbone(listTableEntries(mixed))
			const trainer = new Trainer({ backbone, ...binary, penalties: [0.01, 1] })
			const result = await trainer.execute(mixedRows)
			expect(result.selection).toStrictEqual([
				{ penalty: 0.01, auc: 1 },
				{ penalty: 1, auc: 1 },
			])
			expect(result.record.metrics['penalty']).toBe(1)
		})

		it('keeps the head of the first repeat when it averages more repeats', async () => {
			const backbone = createTableBackbone(listTableEntries(mixed))
			const single = new Trainer({ backbone, ...binary, penalties: [0.1] })
			const double = new Trainer({ backbone, ...binary, penalties: [0.1], repeats: 2 })
			const one = await single.execute(mixedRows)
			const two = await double.execute(mixedRows)
			expect(two.weights).toStrictEqual(one.weights)
			expect(two.held).toStrictEqual(one.held)
			expect(two.record.metrics['repeats']).toBe(2)
		})

		it('refuses a label with fewer rows than folds before it embeds a row', async () => {
			const short = clusters.filter((entry, index) => entry.row.label !== 'beta' || index < 10)
			const recorder = createRecorder<readonly [string]>()
			const backbone = createTableBackbone(listTableEntries(short), { record: recorder.handler })
			const trainer = new Trainer({ backbone, depth: 2, question: CHOICE_QUESTION, folds: 3 })
			const error: unknown = await trainer
				.execute(short.map((entry) => entry.row))
				.catch((caught: unknown) => caught)
			expect(isInferError(error) && error.code).toBe('ARGUMENT')
			expect(isInferError(error) && error.context).toStrictEqual({
				label: 'beta',
				rows: 2,
				folds: 3,
			})
			expect(recorder.count).toBe(0)
		})

		it('refuses rows that leave a question label uncovered or carry a label it lacks', async () => {
			const backbone = createTableBackbone(listTableEntries(clusters))
			const trainer = new Trainer({ backbone, depth: 2, question: CHOICE_QUESTION, folds: 3 })
			const pair = clusters.filter((entry) => entry.row.label !== 'gamma').map((entry) => entry.row)
			const uncovered: unknown = await trainer.execute(pair).catch((caught: unknown) => caught)
			expect(isInferError(uncovered) && uncovered.context).toStrictEqual({ label: 'gamma' })
			const narrow = new Trainer({ backbone, depth: 2, question: PAIR_QUESTION, folds: 3 })
			const rows = clusters.map((entry) => entry.row)
			const foreign: unknown = await narrow.execute(rows).catch((caught: unknown) => caught)
			expect(isInferError(foreign) && foreign.message).toMatch(/"gamma", which the question/)
		})

		it('refuses a state over the backbone limit and a target on a choice', async () => {
			const backbone = createTableBackbone(listTableEntries(clusters), { limit: 3 })
			const trainer = new Trainer({ backbone, depth: 2, question: CHOICE_QUESTION, folds: 3 })
			const rows = clusters.map((entry) => entry.row)
			const long: unknown = await trainer.execute(rows).catch((caught: unknown) => caught)
			expect(isInferError(long) && long.message).toMatch(/encodes to 7 tokens/)
			const options = { backbone, depth: 2, question: CHOICE_QUESTION, target: 'alpha' }
			const target = captureError(() => new Trainer(options))
			expect(isInferError(target) && target.code).toBe('ARGUMENT')
		})

		it('rejects with the ABORT code before any forward, and between the forwards and the fit', async () => {
			const recorder = createRecorder<readonly [string]>()
			const early = createTableBackbone(listTableEntries(mixed), { record: recorder.handler })
			const first = new Trainer({ backbone: early, ...binary, penalties: [0.1] })
			const before: unknown = await first
				.execute(mixedRows, AbortSignal.abort())
				.catch((caught: unknown) => caught)
			expect(isInferError(before) && before.code).toBe('ABORT')
			expect(recorder.count).toBe(0)
			const controller = new AbortController()
			const last = mixedRows.at(-1)?.state
			const late = createTableBackbone(listTableEntries(mixed), {
				record: (state) => {
					if (state === last) controller.abort()
				},
			})
			const second = new Trainer({ backbone: late, ...binary, penalties: [0.1] })
			const after: unknown = await second
				.execute(mixedRows, controller.signal)
				.catch((caught: unknown) => caught)
			expect(isInferError(after) && after.code).toBe('ABORT')
		})

		it('creates one thread host per execute before any forward, and destroys it when the fit refuses', async () => {
			const events = createRecorder<readonly [string]>()
			const backbone = createTableBackbone(listTableEntries(mixed), {
				record: () => events.handler('embed'),
			})
			const trainer = new Trainer({
				backbone,
				...binary,
				penalties: [0.1],
				threads: () => {
					events.handler('threads')
					return createInertHost(2, (call) => events.handler(call))
				},
			})
			const first: unknown = await trainer.execute(mixedRows).catch((caught: unknown) => caught)
			const second: unknown = await trainer.execute(mixedRows).catch((caught: unknown) => caught)
			const codes = [first, second].map((outcome) => isInferError(outcome) && outcome.code)
			expect(codes).toStrictEqual(['THREAD', 'THREAD'])
			const run = ['threads', ...mixedRows.map(() => 'embed'), 'start', 'destroy']
			expect(events.calls.map(([name]) => name)).toStrictEqual([...run, ...run])
		})

		it('keeps every row of each group in one fold and refuses fewer distinct groups than folds', async () => {
			const grouped = clusters.map((entry, index) => ({
				...entry,
				row: { ...entry.row, group: `conv-${index % 6}` },
			}))
			const groupedRows = grouped.map((entry) => entry.row)
			const backbone = createTableBackbone(listTableEntries(grouped))
			const trainer = new Trainer({
				backbone,
				depth: 2,
				question: CHOICE_QUESTION,
				folds: 3,
				penalties: [0.1],
			})
			const result = await trainer.execute(groupedRows)
			const heldSet = new Set(result.held)
			const heldGroups = new Set(
				result.held.flatMap((row) => {
					const group = groupedRows[row]?.group
					return group === undefined ? [] : [group]
				}),
			)
			const fittedGroups = new Set(
				groupedRows.flatMap((row, index) =>
					heldSet.has(index) || row.group === undefined ? [] : [row.group],
				),
			)
			const overlap = [...heldGroups].filter((group) => fittedGroups.has(group))
			expect(overlap).toStrictEqual([])
			expect(result.record.dataset).toBe(await computeDatasetDigest(groupedRows))
			expect(result.record.dataset).not.toBe(
				await computeDatasetDigest(clusters.map((entry) => entry.row)),
			)

			const recorder = createRecorder<readonly [string]>()
			const narrowBackbone = createTableBackbone(listTableEntries(grouped), {
				record: recorder.handler,
			})
			const fewGroups = groupedRows.map((row, index) => ({
				...row,
				group: index % 2 === 0 ? 'g0' : 'g1',
			}))
			const refusal: unknown = await new Trainer({
				backbone: narrowBackbone,
				depth: 2,
				question: CHOICE_QUESTION,
				folds: 3,
				penalties: [0.1],
			})
				.execute(fewGroups)
				.catch((caught: unknown) => caught)
			expect(isInferError(refusal) && refusal.code).toBe('ARGUMENT')
			expect(isInferError(refusal) && refusal.context).toStrictEqual({ groups: 2, folds: 3 })
			expect(recorder.count).toBe(0)
		})

		it('writes a head file learn loads against the same backbone, and the judge answers with it', async () => {
			const source = new MemorySource(buildTinyBase())
			const backbone = await createBackbone(source, { executor: createSerialExecutor() })
			try {
				const states = [
					['refund', ['refund please', 'money back now', 'return this order']],
					['refund', ['refund my card', 'want a refund', 'pay me back']],
					['chatter', ['hello there', 'nice day', 'thanks a lot', 'how are you', 'good night']],
					['fact', ['it is blue', 'the box is big', 'we ship today', 'it costs ten', 'size is m']],
				] as const
				const rows = states.flatMap(([label, texts]) =>
					texts.map((text) => ({ state: `user: ${text}`, label })),
				)
				const options = { backbone, depth: 2, question: NOUL_QUESTION, target: 'refund' }
				const result = await new Trainer({ ...options, folds: 3, penalties: [0.1] }).execute(rows)
				const head = await createHead(new MemorySource(result.bytes), { backbone })
				expect(head.record).toEqual(result.record)
				expect(head.digest).toBe(await digestBytes(result.bytes))
				const judge = createInferJudge({ backbone, heads: [head] })
				const state = rows[0]?.state ?? ''
				const request = { state, questions: { refund: NOUL_QUESTION } }
				const answer = await judge.ask(request, new AbortController().signal)
				const feature = await backbone.embed(backbone.tokenizer.encode(state), 2)
				const logits = computeHeadLogits(result.weights, [feature])
				const calibration = result.record.calibration
				const [noul] = computeDistributions(logits, 2, calibration, backbone.strict)
				expect(answer.refusals).toBeUndefined()
				expect(answer.answers['refund']).toStrictEqual({ form: 'noul', noul })
			} finally {
				await backbone.destroy()
			}
		})
	})
})
