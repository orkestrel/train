import type {
	CanaryMeasures,
	DecontamDraw,
	DecontamRow,
	DecontamTally,
} from '../../studies/decontam/index.ts'
import { renderNDJSON } from '@orkestrel/ndjson'
import { createScratch } from '@orkestrel/test/server'
import { writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { zstdCompressSync } from 'node:zlib'
import { describe, expect, it } from 'vitest'
import {
	buildCanaryControls,
	buildCanaryHoldout,
	buildCanaryReport,
	buildCanaryVerdict,
	buildCleanCode,
	buildCleanRow,
	buildDecontamIndex,
	buildDecontamView,
	CANARY_DECLARATION,
	CANARY_SOURCES,
	collectDecontamWindows,
	computeCanaryDigest,
	computeDecontamMarkedVerdict,
	computeDecontamStability,
	computeDecontamTally,
	computeDecontamVerdict,
	DECONTAM_FINGERPRINT_LEXEMES,
	DECONTAM_V2_SOURCE_DIGEST,
	drawCanaryRows,
	escapeCanaryText,
	extractDecontamLexemes,
	extractDecontamSymbols,
	extractDecontamTables,
	extractDecontamText,
	loadDecontamSidecar,
	markDecontamEnvelopeWords,
	normalizeDecontamNames,
	normalizeDecontamText,
	parseDecontamRow,
	parseDecontamRows,
	readCanaryCandidates,
	reformatCanaryCode,
	renameCanaryCode,
	reorderCanaryTable,
	retainCanaryCandidates,
	serializeDecontamSidecar,
} from '../../studies/decontam/index.ts'

const KEY = new Uint8Array(32).fill(7)
const SIDECAR_KEY = new Uint8Array(32).fill(19)

const CLEAN: DecontamTally = { rows: 334, dropped: 0, categories: {} }
const CAUGHT: DecontamTally = { rows: 40, dropped: 40, categories: { exact: 40 } }

const MEASURES: CanaryMeasures = {
	clean: { B3: CLEAN, B5: CLEAN, B6: CLEAN },
	pairs: { rows: 120, dropped: 0, categories: {} },
	planted: {
		exact: CAUGHT,
		escaped: CAUGHT,
		embedded: CAUGHT,
		rekeyed: CAUGHT,
		reformatted: CAUGHT,
		renamed: CAUGHT,
		symbol: CAUGHT,
		reordered_table: CAUGHT,
	},
	normalizer: { texts: 2_000, stable: 2_000, refused: 0 },
	synthetic: false,
}

function buildProse(prompt: string, completion = ''): DecontamRow {
	return { id: 'submitted', bucket: 'B6', prompt, completion }
}

function buildCode(prompt: string): DecontamRow {
	return { id: 'submitted', bucket: 'B3', prompt, completion: '' }
}

describe('normalizeDecontamText', () => {
	it.each([
		['line ends', 'one\r\ntwo\rthree\n', 'one\ntwo\nthree\n'],
		['one entity level', 'a &lt; b', 'a < b'],
		['two entity levels', 'a &amp;lt; b', 'a < b'],
		['three entity levels', 'a &amp;amp;lt; b', 'a < b'],
		['a full-width entity', '＆lt；', '<'],
		['a numeric carriage return', 'one&#13;two', 'one\ntwo'],
		['full-width letters', 'ＡＢＣ ﬁt', 'ABC fit'],
		['a hexadecimal entity', '&#x3C;p&#x3e;', '<p>'],
		['unknown and invalid entities', '&toString; &#0; &#xD800; &', '&toString; &#0; &#xD800; &'],
	])('returns a fixed point for %s', (_label, source, expected) => {
		const once = normalizeDecontamText(source)
		expect(once).toBe(expected)
		expect(normalizeDecontamText(once ?? '')).toBe(once)
	})

	it('refuses a fourth entity level', () => {
		expect(normalizeDecontamText('a &amp;amp;amp;lt; b')).toBeUndefined()
	})

	it('counts refused texts apart from stable ones', () => {
		expect(computeDecontamStability(['a &amp;lt; b', '&amp;amp;amp;lt;', 'plain'])).toEqual({
			texts: 3,
			stable: 2,
			refused: 1,
		})
	})
})

describe('extractDecontamText', () => {
	it('keeps free values in canonical key order and removes the pinned envelope', () => {
		const left =
			'{"status":"answer","unit":"USD","steps":[{"id":"s1","op":"minus","quote":"12.5"}]}'
		const right =
			'{"steps":[{"quote":"12.5","op":"minus","id":"s1"}],"unit":"USD","status":"answer"}'
		expect(extractDecontamText(left, false)).toBe('12.5\nUSD')
		expect(extractDecontamText(right, false)).toBe('12.5\nUSD')
	})

	it('keeps an unpinned key and a pinned key value outside the enumeration', () => {
		expect(extractDecontamText('{"harbor":"north","status":"answered"}', false)).toBe(
			'harbor\nnorth\nanswered',
		)
	})

	it('removes a declared schema and keeps prose that only resembles one', () => {
		expect(extractDecontamText(`${CANARY_DECLARATION}\nRecord:`, false)?.trim()).toBe('Record:')
		const prose = 'Fields: score=the applicant said that the score was never sent (points)'
		expect(extractDecontamText(prose, false)).toBe(prose)
	})

	it('refuses a duplicate key that hides an earlier value', () => {
		expect(extractDecontamText('{"quote":"hidden","quote":"shown"}', false)).toBeUndefined()
	})

	it('keeps object literals inside source code', () => {
		const code = 'const row = {"status":"answer"}'
		expect(extractDecontamText(code, true)).toBe(code)
		const unpinned = 'const row = {"harbor":1,"status":"answer"}\nconst list = [1, 2]'
		expect(extractDecontamText(unpinned, true)).toBe(unpinned)
	})

	it('removes an escaped envelope that text surrounds on one line of a code row', () => {
		const text =
			'fix: {&quot;status&quot;:&quot;repaired&quot;,&quot;code&quot;:&quot;const a = 1&quot;} now'
		expect(extractDecontamText(text, true)).toBe('fix: \nconst a = 1\n now')
	})

	it('removes each envelope when one line holds two', () => {
		const text = 'a {"harbor":"north"} b {"harbor":"south"} c'
		expect(extractDecontamText(text, false)).toBe('a \nharbor\nnorth\n b \nharbor\nsouth\n c')
	})
})

describe('extractDecontamTables', () => {
	it('sorts the non-trivial cells of each block and leaves out a small one', () => {
		const text = [
			'Title',
			'| Zone | Sales |',
			'| --- | ---: |',
			'| **North** | 1,200 |',
			'| south | 900 |',
			'',
			'note | n/a',
		].join('\n')
		expect(extractDecontamTables(text)).toEqual([
			['1200', '900', 'north', 'sales', 'south', 'zone'],
		])
	})
})

describe('extractDecontamLexemes', () => {
	it('ignores comments, quotes, semicolons, and trailing commas', () => {
		const plain = "const rows = [1_000, 'it\\'s'] // note"
		const layout = 'const rows = [\n  1000, /* moved */\n  "it\'s",\n];'
		expect(extractDecontamLexemes(layout)).toEqual(extractDecontamLexemes(plain))
		expect(extractDecontamLexemes(plain)).toEqual([
			'const',
			'rows',
			'=',
			'[',
			'1000',
			',',
			'"it\'s"',
			']',
		])
	})

	it('reads a regular expression as one token and a division as an operator', () => {
		expect(extractDecontamLexemes('match(/[/"]+/g)')).toEqual(['match', '(', '/[/"]+/g', ')'])
		expect(extractDecontamLexemes('width / 2 / scale')).toEqual(['width', '/', '2', '/', 'scale'])
	})

	it('keeps literals and keywords when names change', () => {
		const left = normalizeDecontamNames(extractDecontamLexemes('return total + rate * 3'))
		const right = normalizeDecontamNames(extractDecontamLexemes('return sum + share * 3'))
		const other = normalizeDecontamNames(extractDecontamLexemes('return sum + share * 4'))
		expect(left).toEqual(right)
		expect(left).not.toEqual(other)
	})
})

describe('computeDecontamVerdict', () => {
	const controls = buildCanaryControls(6)
	const index = buildDecontamIndex(
		controls.holdouts.map((sample) => sample.row),
		KEY,
	)
	const sample = buildCanaryHoldout('B3', 0)

	it('passes clean rows that share a schema envelope with a holdout', () => {
		expect(controls.pairs.map((row) => row.bucket)).toEqual(
			expect.arrayContaining(['B3', 'B5', 'B6']),
		)
		expect(computeDecontamTally(index, controls.pairs)).toEqual({
			rows: 18,
			dropped: 0,
			categories: {},
		})
	})

	it('drops the same clean table and record rows when the envelope is kept', () => {
		const kept = buildDecontamIndex(
			controls.holdouts.map((entry) => entry.row),
			KEY,
			false,
		)
		const pairs = controls.pairs.filter((row) => row.bucket !== 'B3')
		expect(computeDecontamTally(kept, pairs)).toEqual({
			rows: 12,
			dropped: 12,
			categories: { ngram: 12 },
		})
	})

	it('drops every planted copy', () => {
		const missed = controls.planted.filter(
			(entry) => !computeDecontamVerdict(index, entry.row).dropped,
		)
		expect(missed).toEqual([])
	})

	it('drops a row whose answer repeats holdout values under another prompt', () => {
		const holdout = buildCanaryHoldout('B5', 0).row
		const row = { ...holdout, id: 'submitted', prompt: 'State the program.' }
		expect(computeDecontamVerdict(index, row)).toEqual({
			id: 'submitted',
			dropped: true,
			category: 'ngram',
		})
	})

	it('drops reformatted and renamed code as structural copies', () => {
		const expected = { id: 'submitted', dropped: true, category: 'structural' }
		expect(computeDecontamVerdict(index, buildCode(reformatCanaryCode(sample.code)))).toEqual(
			expected,
		)
		expect(computeDecontamVerdict(index, buildCode(renameCanaryCode(sample)))).toEqual(expected)
	})

	it('drops sealed G5 prose inside a code row', () => {
		const prompt = buildCanaryHoldout('B5', 0).row.prompt
		const question = prompt.split('\n').find((line) => line.startsWith('Q:')) ?? ''
		const expected = { id: 'submitted', dropped: true, category: 'ngram' }
		expect(question).not.toBe('')
		expect(
			computeDecontamVerdict(index, buildCode(`// ${question}\nexport const limit = 1`)),
		).toEqual(expected)
		expect(computeDecontamVerdict(index, buildCode(`export const note = \`${question}\``))).toEqual(
			expected,
		)
	})

	it('drops renamed code that sits inside other code', () => {
		const submitted = buildCode(
			[buildCleanCode('before'), renameCanaryCode(sample), buildCleanCode('after')].join('\n'),
		)
		const lexemes = buildDecontamView(submitted)?.lexemes ?? []
		const literal = collectDecontamWindows(KEY, 'code', lexemes, DECONTAM_FINGERPRINT_LEXEMES)
		expect(literal.filter((digest) => index.fingerprints.has(digest))).toEqual([])
		expect(computeDecontamVerdict(index, submitted)).toEqual({
			id: 'submitted',
			dropped: true,
			category: 'structural',
		})
	})

	it('drops an escaped, text-wrapped repair envelope by its stripped code', () => {
		const submitted = buildCode(
			`Please review this change:\n${escapeCanaryText(sample.row.prompt)}\nThank you.`,
		)
		const view = buildDecontamView(submitted)
		const windows = collectDecontamWindows(
			KEY,
			'code',
			view?.lexemes ?? [],
			DECONTAM_FINGERPRINT_LEXEMES,
		)
		expect(view?.prompt.text).not.toContain('"schema"')
		expect(windows.some((digest) => index.fingerprints.has(digest))).toBe(true)
		expect(computeDecontamVerdict(index, submitted)).toEqual({
			id: 'submitted',
			dropped: true,
			category: 'structural',
		})
	})

	it('drops a holdout table whose rows and columns are reordered', () => {
		const holdout = buildProse(
			[
				'| region | units | price |',
				'| --- | --- | --- |',
				'| north | 14 | 250 |',
				'| south | 31 | 975 |',
			].join('\n'),
		)
		const local = buildDecontamIndex([holdout], KEY)
		const reordered = [
			'| price | region | units |',
			'|---|---|---|',
			'| 975 | south | 31 |',
			'| 250 | north | 14 |',
		].join('\n')
		expect(computeDecontamVerdict(local, buildProse(reordered))).toEqual({
			id: 'submitted',
			dropped: true,
			category: 'structural',
		})
		const table = buildCanaryHoldout('B5', 0).row.prompt
		expect(computeDecontamVerdict(index, buildProse(reorderCanaryTable(table))).category).toBe(
			'structural',
		)
	})

	it('passes a table with another cell and a reordered table under six cells', () => {
		const holdout = buildProse('region | units | price\nnorth | 14 | 250\nsouth | 31 | 975')
		const small = buildProse('region | units\nnorth | 14\nprice')
		const local = buildDecontamIndex([holdout, small], KEY)
		const rows = [
			buildProse('price | region | units\n975 | south | 31\n250 | north | 15'),
			buildProse('price\n14 | north\nunits | region'),
		]
		expect(computeDecontamTally(local, rows)).toEqual({ rows: 2, dropped: 0, categories: {} })
	})

	it('passes a shared code run under 50 lexical tokens', () => {
		const shared =
			'export function measure(rows: readonly number[]): number {\n\treturn rows.length\n}'
		const local = buildDecontamIndex([buildCode(`${shared}\nexport const first = [1, 2, 3]`)], KEY)
		const submitted = buildCode(`${shared}\nexport const other = [4, 5, 6]`)
		expect(extractDecontamLexemes(shared).length).toBeLessThan(50)
		expect(computeDecontamVerdict(local, submitted)).toEqual({ id: 'submitted', dropped: false })
	})

	it('drops a short row that names a holdout symbol and passes common short sentences', () => {
		const [symbol = ''] = sample.symbols
		expect(computeDecontamVerdict(index, buildProse(`Call ${symbol} first`)).category).toBe(
			'structural',
		)
		const sentences = [
			'Call the function first',
			'The filter admits entries',
			'Use addEventListener',
		]
		const rows = sentences.map((sentence) => buildProse(sentence))
		expect(computeDecontamTally(index, rows).dropped).toBe(0)
	})

	it('needs two shared 8-grams outside an answer, or a fixed share of one holdout', () => {
		const phrase = 'alder birch cedar dogwood elm fir gum hazel'
		const long = buildProse(
			`${phrase} iris juniper kapok larch maple nutmeg oak pine quince rowan spruce teak`,
		)
		const wide = buildDecontamIndex([long], KEY)
		const narrow = buildDecontamIndex([buildProse(`${phrase} iris juniper`)], KEY)
		expect(computeDecontamVerdict(wide, buildProse(`old ${phrase} grove`)).dropped).toBe(false)
		expect(computeDecontamVerdict(wide, buildProse(`old ${phrase} iris grove`)).category).toBe(
			'ngram',
		)
		expect(computeDecontamVerdict(narrow, buildProse(`old ${phrase} grove`)).category).toBe(
			'containment',
		)
	})

	it('drops a malformed row and refuses a malformed holdout', () => {
		const malformed = buildProse('&amp;amp;amp;lt;')
		expect(computeDecontamVerdict(index, malformed).category).toBe('malformed')
		expect(() => buildDecontamIndex([malformed], KEY)).toThrow('malformed holdout')
	})

	it('holds no holdout text in its index', () => {
		const view = buildDecontamView(sample.row)
		expect(view?.lexemes).toContain(sample.symbols[0])
		const digests = [...index.symbols, ...index.exact, ...index.runs, ...index.fingerprints]
		expect(digests.every((digest) => /^[\w+/]{43}=$/.test(digest))).toBe(true)
	})
})

describe('extractDecontamSymbols', () => {
	it('keeps invented identifiers and ignores prose and public names', () => {
		const text = 'The kestrelQuorumLatch and HARBOR_TIDE_LIMIT wrap querySelector in TypeScript'
		expect(extractDecontamSymbols(text)).toEqual(['kestrelQuorumLatch', 'HARBOR_TIDE_LIMIT'])
	})
})

describe('buildCanaryVerdict', () => {
	it('reports exact rates and passes at the drop limit', () => {
		const clean = {
			B3: { rows: 400, dropped: 10, categories: { ngram: 10 } },
			B5: { rows: 300, dropped: 0, categories: {} },
			B6: { rows: 300, dropped: 0, categories: {} },
		}
		expect(buildCanaryVerdict({ ...MEASURES, clean })).toEqual({
			cleanDropRate: 0.01,
			envelopeDropRate: 0,
			plantedCopyCatchRate: 1,
			idempotenceRate: 1,
			checks: {
				provenance: true,
				rows: true,
				clean: true,
				pairs: true,
				planted: true,
				normalizer: true,
			},
			passed: true,
		})
	})

	it('fails synthetic clean rows unless the caller admits them', () => {
		const measures = { ...MEASURES, synthetic: true }
		const refused = buildCanaryVerdict(measures)
		expect(refused.checks.provenance).toBe(false)
		expect(refused.passed).toBe(false)
		expect(buildCanaryVerdict(measures, { fallback: true }).passed).toBe(true)
	})

	it('fails when one more clean row drops', () => {
		const clean = {
			B3: { rows: 400, dropped: 11, categories: { ngram: 11 } },
			B5: { rows: 300, dropped: 0, categories: {} },
			B6: { rows: 300, dropped: 0, categories: {} },
		}
		const verdict = buildCanaryVerdict({ ...MEASURES, clean })
		expect(verdict.cleanDropRate).toBe(0.011)
		expect(verdict.checks.clean).toBe(false)
		expect(verdict.passed).toBe(false)
	})

	it('fails when one planted copy is missed', () => {
		const symbol = { rows: 40, dropped: 39, categories: { structural: 39 } }
		const verdict = buildCanaryVerdict({
			...MEASURES,
			planted: { ...MEASURES.planted, symbol },
		})
		expect(verdict.plantedCopyCatchRate).toBe(319 / 320)
		expect(verdict.passed).toBe(false)
	})

	it('fails for a short bucket, an unplanted copy, and an unstable text', () => {
		const empty = { rows: 0, dropped: 0, categories: {} }
		const short = { ...MEASURES.clean, B5: { ...CLEAN, rows: 299 } }
		const checks = [
			buildCanaryVerdict({ ...MEASURES, clean: short }).checks.rows,
			buildCanaryVerdict({ ...MEASURES, planted: { ...MEASURES.planted, renamed: empty } }).checks
				.planted,
			buildCanaryVerdict({ ...MEASURES, normalizer: { texts: 9, stable: 8, refused: 0 } }).checks
				.normalizer,
		]
		expect(checks).toEqual([false, false, false])
	})

	it('fails closed when nothing was measured', () => {
		const empty = { rows: 0, dropped: 0, categories: {} }
		const verdict = buildCanaryVerdict({
			clean: { B3: empty, B5: empty, B6: empty },
			pairs: empty,
			planted: {
				exact: empty,
				escaped: empty,
				embedded: empty,
				rekeyed: empty,
				reformatted: empty,
				renamed: empty,
				symbol: empty,
				reordered_table: empty,
			},
			normalizer: { texts: 0, stable: 0, refused: 0 },
			synthetic: false,
		})
		expect(verdict).toMatchObject({ cleanDropRate: 1, plantedCopyCatchRate: 0, passed: false })
	})
})

describe('buildCanaryReport', () => {
	it('passes admitted synthetic rows, marks them, and holds no row text or id', () => {
		const draws = (['B3', 'B5', 'B6'] as const).map((bucket): DecontamDraw => ({
			bucket,
			rows: Array.from({ length: 334 }, (_, ordinal) => buildCleanRow(bucket, 500 + ordinal)),
			origins: [{ bucket, provenance: 'synthetic', rows: 334 }],
		}))
		const controls = buildCanaryControls(4)
		const input = {
			draws,
			controls,
			key: KEY,
			sidecarKey: SIDECAR_KEY,
			generatedAt: '2026-12-21T00:00:00.000Z',
		}
		const report = buildCanaryReport({ ...input, fallback: true })
		const refused = buildCanaryReport(input)
		expect(refused.checks.provenance).toBe(false)
		expect(refused.passed).toBe(false)
		expect(report.planted.reordered_table).toEqual({
			rows: 4,
			dropped: 4,
			categories: { structural: 4 },
		})
		expect(report).toMatchObject({
			cleanDropRate: 0,
			envelopeDropRate: 0,
			plantedCopyCatchRate: 1,
			idempotenceRate: 1,
			passed: true,
			synthetic: true,
		})
		expect(report.unstripped.pairs.dropped).toBe(8)
		expect(report.v2.mode).toBe('keyed-sidecar')
		expect(report.v2.passed).toBe(true)
		expect(report.v2.cleanDropRate).toBe(0)
		expect(report.v2.envelopeDropRate).toBe(0)
		expect(report.v2.plantedCopyCatchRate).toBe(1)
		expect(report.v2.sidecarDigest).toMatch(/^[0-9a-f]{64}$/)
		expect(report.v2.directImmutableEnvelopeMarking.passed).toBe(false)
		expect(report.v2.directImmutableEnvelopeMarking.planted.reordered_table).toEqual({
			rows: 4,
			dropped: 4,
			categories: { structural: 4 },
		})
		expect(report.v2.planted.reordered_table).toEqual({
			rows: 4,
			dropped: 4,
			categories: { structural: 4 },
		})
		const text = JSON.stringify(report)
		const secrets = controls.holdouts.flatMap((sample) => [sample.row.id, ...sample.symbols])
		expect(secrets.filter((secret) => text.includes(secret))).toEqual([])
	})
})

describe('v2 envelope-marking path', () => {
	it('marks pinned declaration lines and JSON envelope keys as envelope words', () => {
		const text = `${CANARY_DECLARATION}\nDocument 1: Alpha beta gamma.`
		const flags = markDecontamEnvelopeWords(text, false)
		expect(flags.slice(0, 6).every(Boolean)).toBe(true)
		expect(flags.slice(-5).every((flag) => !flag)).toBe(true)
		const program = JSON.stringify({
			status: 'answer',
			reason: 'missing_cell',
			quote: 'unique phrase from table cell',
		})
		const jsonFlags = markDecontamEnvelopeWords(program, false)
		expect(jsonFlags.slice(0, 5).every(Boolean)).toBe(true)
		expect(jsonFlags.slice(-5).every((flag) => !flag)).toBe(true)
	})

	it('skips wholly-envelope v2 windows, drops boundary-straddling pairs, and catches free-value or exact matches', () => {
		const plainDecl = [
			'Schema: score=num, ratio=num, years=num, collateral=bool',
			'Fields: score=Credit score (points), ratio=Debt ratio (percent), years=Operating years (years), collateral=Verified collateral (present or absent)',
		].join('\n')
		const plainHoldout = {
			id: 'plain-holdout',
			bucket: 'B6' as const,
			prompt: `${plainDecl}\nDocument 1: Alpha clerk logged 123456 for harbor venture.\nRecord:`,
			completion: 'Approved: harbor.',
		}
		const plainIndex = buildDecontamIndex([plainHoldout], KEY, false)
		const distinctBoundary = {
			id: 'distinct-boundary',
			bucket: 'B6' as const,
			prompt: `${plainDecl}\nMemo 9: Intake slip 442190 logged separately with verified collateral.\nSummary:`,
			completion: 'Approved: clean.',
		}
		expect(computeDecontamMarkedVerdict(plainIndex, distinctBoundary)).toEqual({
			id: distinctBoundary.id,
			dropped: false,
		})
		const holdout = buildCanaryHoldout('B6', 0)
		const pair = buildCleanRow('B6', 0)
		const v2 = buildDecontamIndex([holdout.row], KEY, false)
		// A real B6 pair shares "Document 1" immediately after CANARY_DECLARATION, so boundary-straddling
		// 8-grams still count against immutable unstripped v2 (spec §1.5 line 151).
		expect(computeDecontamMarkedVerdict(v2, pair)).toEqual({
			id: pair.id,
			dropped: true,
			category: 'ngram',
		})
		expect(computeDecontamMarkedVerdict(v2, holdout.row)).toEqual({
			id: holdout.row.id,
			dropped: true,
			category: 'exact',
		})
		const embedded = {
			id: 'embedded-free',
			bucket: 'B6' as const,
			prompt: `${pair.prompt}\n${holdout.row.prompt}`,
			completion: pair.completion,
		}
		expect(computeDecontamMarkedVerdict(v2, embedded).dropped).toBe(true)
	})
})

describe('keyed v2 sidecar serialization', () => {
	it('round-trips a stripped index with zero plaintext and refuses tampering', () => {
		const controls = buildCanaryControls(3)
		const holdouts = controls.holdouts.map((sample) => sample.row)
		const index = buildDecontamIndex(holdouts, SIDECAR_KEY, true)
		const payload = serializeDecontamSidecar(
			index,
			DECONTAM_V2_SOURCE_DIGEST,
			'2026-12-21T00:00:00.000Z',
		)
		const json = JSON.stringify(payload)
		const secrets = controls.holdouts.flatMap((sample) => [sample.row.id, ...sample.symbols])
		expect(secrets.filter((secret) => json.includes(secret))).toEqual([])
		const loaded = loadDecontamSidecar(JSON.parse(json), SIDECAR_KEY)
		expect(computeDecontamTally(loaded, controls.pairs)).toEqual({
			rows: 9,
			dropped: 0,
			categories: {},
		})
		const missed = controls.planted.filter(
			(entry) => !computeDecontamVerdict(loaded, entry.row).dropped,
		)
		expect(missed).toEqual([])
		expect(() => loadDecontamSidecar(payload, KEY)).toThrow('key verification')
		expect(() =>
			loadDecontamSidecar({ ...payload, sourceV2Digest: '0'.repeat(64) }, SIDECAR_KEY),
		).toThrow('indexDigest')
		expect(() =>
			loadDecontamSidecar({ ...payload, normalizerVersion: '0.0.0' }, SIDECAR_KEY),
		).toThrow('normalizerVersion')
		expect(() =>
			loadDecontamSidecar({ ...payload, exact: [...payload.exact, 'tampered'] }, SIDECAR_KEY),
		).toThrow('counts mismatch')
		const unstripped = buildDecontamIndex(holdouts, SIDECAR_KEY, false)
		expect(() =>
			serializeDecontamSidecar(unstripped, DECONTAM_V2_SOURCE_DIGEST, '2026-12-21T00:00:00.000Z'),
		).toThrow('unstripped')
	})
})

describe('drawCanaryRows', () => {
	it('reads feed and cache rows, applies the source filter, and marks synthetic fill', async () => {
		const scratch = createScratch()
		try {
			const harbor = `def harbor():\n${'    berth = 1\n'.repeat(20)}`
			const lagoon = `fn lagoon() {\n${'    let tide = 2;\n'.repeat(20)}}`
			const pelican = `SELECT ${'pelican, '.repeat(30)}1`
			writeFileSync(
				join(scratch.path, 'cache.jsonl.zst'),
				zstdCompressSync(
					renderNDJSON([
						{ text: harbor + 'export const harbor = 1 ' },
						{
							chunks: [
								{ shardRow: { record: {}, text: lagoon }, document: {} },
								{ shardRow: { record: {}, text: 'def short(): pass' }, document: {} },
							],
						},
						{ row: { text: pelican } },
					]),
				),
			)
			scratch.write(
				'feed.jsonl',
				renderNDJSON([
					{ prompt: 'Table one', completion: '1', group: 'ticker-ONE' },
					{ prompt: 'Loan one', completion: '2', group: 'domain-loan' },
				]),
			)
			const code = await drawCanaryRows(scratch.path, {
				bucket: 'B3',
				provenance: 'cache',
				path: 'cache.jsonl.zst',
				divisor: 1,
			})
			const table = await drawCanaryRows(scratch.path, {
				bucket: 'B5',
				provenance: 'feed',
				path: 'feed.jsonl',
				group: 'ticker-',
				divisor: 1,
			})
			expect(code.rows).toHaveLength(334)
			expect(code.origins).toEqual([
				{ bucket: 'B3', provenance: 'cache', path: 'cache.jsonl.zst', rows: 3 },
				{ bucket: 'B3', provenance: 'synthetic', rows: 331 },
			])
			expect(table.rows[0]?.prompt).toBe('Table one')
			expect(table.origins.map((origin) => origin.rows)).toEqual([1, 332])
		} finally {
			scratch.destroy()
		}
	})

	it('keeps the quota of smallest digests while it reads', async () => {
		const scratch = createScratch()
		try {
			const records = Array.from({ length: 400 }, (_, ordinal) => ({
				prompt: `Table ${ordinal}`,
				completion: '1',
			}))
			scratch.write('feed.jsonl', renderNDJSON([...records, ...records]))
			const candidates = await readCanaryCandidates(join(scratch.path, 'feed.jsonl'), {
				bucket: 'B5',
				provenance: 'feed',
				path: 'feed.jsonl',
				divisor: 1,
			})
			const expected = records
				.map((record) => computeCanaryDigest(`${record.prompt}\n${record.completion}`))
				.toSorted()
				.slice(0, 333)
			expect(candidates.map((candidate) => candidate.digest)).toEqual(expected)
		} finally {
			scratch.destroy()
		}
	})

	it('names only sources outside the vault', () => {
		expect(CANARY_SOURCES.filter((source) => /seal|looks/i.test(source.path))).toEqual([])
	})
})

describe('retainCanaryCandidates', () => {
	it('drops the largest digests past the limit across batches', () => {
		const kept = new Map<string, DecontamRow>()
		const row = buildProse('harbor')
		retainCanaryCandidates(
			kept,
			[
				{ digest: 'd', row },
				{ digest: 'b', row },
			],
			2,
		)
		retainCanaryCandidates(
			kept,
			[
				{ digest: 'c', row },
				{ digest: 'a', row },
			],
			2,
		)
		expect([...kept.keys()].toSorted()).toEqual(['a', 'b'])
	})
})

describe('parseDecontamRows', () => {
	it('reads one row from the text of every chunk', () => {
		const record = {
			chunks: [
				{ shardRow: { record: {}, text: 'one' }, document: {} },
				{ shardRow: { record: {}, text: 'two' }, document: {} },
				{ shardRow: {}, document: {} },
				'three',
			],
		}
		expect(parseDecontamRows(record, 'B3', 'row').map((row) => row.prompt)).toEqual(['one', 'two'])
		expect(parseDecontamRow(record, 'B3', 'row')?.prompt).toBe('one\ntwo')
		expect(parseDecontamRows({ chunks: [] }, 'B3', 'row')).toEqual([])
		expect(parseDecontamRow({ chunks: [] }, 'B3', 'row')).toBeUndefined()
	})
})

describe('parseDecontamRow', () => {
	it('returns undefined when no text field exists', () => {
		expect(parseDecontamRow({ digest: 'a' }, 'B3', 'row')).toBeUndefined()
		expect(parseDecontamRow('text', 'B3', 'row')).toBeUndefined()
	})
})
