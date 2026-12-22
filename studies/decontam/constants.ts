import type { DecontamBucket, DecontamSchema, DecontamSource } from './types.ts'

/** Names the canary report schema version. */
export const CANARY_SCHEMA = 'orkestrel.decontam-canary/v1'

/** Names the serialized read-only keyed `v2` sidecar schema version. */
export const DECONTAM_SIDECAR_SCHEMA = 'orkestrel.decontam-v2-sidecar/v1'

/** Labels the key-verification HMAC stored inside a keyed `v2` sidecar payload. */
export const DECONTAM_SIDECAR_KEY_CHECK_LABEL = 'orkestrel-v2-sidecar-key-check-v1'

/** Pins the immutable `v2` vault logical digest that the keyed sidecar supplements. */
export const DECONTAM_V2_SOURCE_DIGEST =
	'968ed87464c2d9844387666cabf9320ff7edfba5f791ed63142c8e786ab13287'

/** Names the normalizer version that a guard, a hasher, and an ingest must share. */
export const DECONTAM_NORMALIZER_VERSION = '1.1.0'

/** Names the version of the pinned schema list, prompt declarations, and envelope detection. */
export const DECONTAM_ENVELOPE_VERSION = '1.1.0'

/** Lists the `v7` buckets the canary samples. */
export const DECONTAM_BUCKETS = Object.freeze(['B3', 'B5', 'B6'] as const)

/**
 * Lists the categories a verdict can report.
 *
 * @remarks
 * `ngram` covers every n-gram rule, and `structural` covers every code, identifier, and table
 * cell-set rule, so a category reveals no answer field and no holdout symbol. `malformed` marks a
 * row that the normalizer or the JSON reader refuses.
 */
export const DECONTAM_CATEGORIES = Object.freeze([
	'malformed',
	'exact',
	'ngram',
	'containment',
	'structural',
] as const)

/** Lists the planted copies the canary must catch. */
export const DECONTAM_PLANTS = Object.freeze([
	'exact',
	'escaped',
	'embedded',
	'rekeyed',
	'reformatted',
	'renamed',
	'symbol',
	'reordered_table',
] as const)

/** Lists the origins a clean canary row can have. */
export const DECONTAM_PROVENANCES = Object.freeze(['feed', 'cache', 'synthetic'] as const)

/** Bounds the normalizer passes. A text that still changes after the last one is refused. */
export const DECONTAM_PASSES = 3

/** Fixes the words in a window that drops a row on one match. */
export const DECONTAM_RUN_WORDS = 13

/** Fixes the words in a window that drops a row on one answer match or repeated other matches. */
export const DECONTAM_GRAM_WORDS = 8

/** Fixes the distinct 8-gram matches outside an answer field that drop a row. */
export const DECONTAM_GRAM_MATCHES = 2

/** Fixes the share of one holdout row's 8-grams that drops a row. */
export const DECONTAM_CONTAINMENT = 0.2

/** Fixes the lexical tokens a shared code run needs. */
export const DECONTAM_FINGERPRINT_LEXEMES = 50

/** Fixes the shortest identifier the rare-identifier rule reads. */
export const DECONTAM_SYMBOL_LENGTH = 6

/** Fixes the non-trivial cells a table needs before its cell set is compared. */
export const DECONTAM_TABLE_CELLS = 6

/** Matches a table row: a line with a pipe, or with a tab between two visible characters. */
export const DECONTAM_TABLE_PATTERN = /\||\S\t+\S/

/** Splits a table row into cells. */
export const DECONTAM_CELL_PATTERN = /\||\t+/

/** Matches a cell that carries no content: one character, a rule line, or a not-available mark. */
export const DECONTAM_TRIVIAL_PATTERN = /^(?:.?|[\s:—–-]*|n\/a)$/u

/** Fixes the pinned keys an object inside source code needs before it reads as an envelope. */
export const DECONTAM_ENVELOPE_KEYS = 2

/** Matches a bracket that can open a JSON container. */
export const DECONTAM_OPENER_PATTERN = /\{(?=\s*["}])|\[(?=\s*["{[\]\-\dtfn])/g

/** Matches a JSON string, a bracket, or a quote that opens no complete string. */
export const DECONTAM_BRACKET_PATTERN = /"[^"\\\n]*(?:\\.[^"\\\n]*)*"|[{}[\]]|"/g

/** Maps the named HTML entities the normalizer decodes. */
export const DECONTAM_ENTITIES: Readonly<Record<string, string>> = Object.freeze({
	amp: '&',
	lt: '<',
	gt: '>',
	quot: '"',
	apos: "'",
	nbsp: '\u00A0',
	ensp: '\u2002',
	emsp: '\u2003',
	thinsp: '\u2009',
	ndash: '\u2013',
	mdash: '\u2014',
	lsquo: '\u2018',
	rsquo: '\u2019',
	ldquo: '\u201C',
	rdquo: '\u201D',
	hellip: '\u2026',
	bull: '\u2022',
	middot: '\u00B7',
	copy: '\u00A9',
	reg: '\u00AE',
	trade: '\u2122',
	deg: '\u00B0',
	plusmn: '\u00B1',
	times: '\u00D7',
	divide: '\u00F7',
	cent: '\u00A2',
	pound: '\u00A3',
	yen: '\u00A5',
	euro: '\u20AC',
	sect: '\u00A7',
	para: '\u00B6',
	laquo: '\u00AB',
	raquo: '\u00BB',
	lbrace: '{',
	rbrace: '}',
	lbrack: '[',
	rbrack: ']',
	colon: ':',
	comma: ',',
	NewLine: '\n',
	Tab: '\t',
})

/** Matches one HTML entity: decimal, hexadecimal, or named. */
export const DECONTAM_ENTITY_PATTERN = /&(?:#(\d{1,7})|#[xX]([\da-fA-F]{1,6})|([a-zA-Z]{2,8}));/g

/** Matches one comparison word: letters, digits, and underscores, with inner numeric separators. */
export const DECONTAM_WORD_PATTERN = /[\p{L}\p{M}\p{N}_]+(?:[.,]\p{N}+)*/gu

/** Matches one identifier. */
export const DECONTAM_IDENTIFIER_PATTERN = /[\p{L}_$][\p{L}\p{M}\p{N}_$]*/gu

/** Matches the inner case change, underscore, or dollar sign that an English prose word lacks. */
export const DECONTAM_SYMBOL_PATTERN = /[\p{Ll}\p{N}]\p{Lu}|[\p{L}\p{N}][_$]+[\p{L}\p{N}]/u

/** Matches each JSON string, and captures the colon that makes it an object key. */
export const DECONTAM_KEY_PATTERN = /"[^"\\]*(?:\\.[^"\\]*)*"(\s*:)?/g

/** Matches a generated step id. */
export const DECONTAM_STEP_PATTERN = /^s[1-9]\d?$/

/** Lists the keys whose value can be a generated step id. */
export const DECONTAM_STEP_KEYS: ReadonlySet<string> = new Set(['id', 'step', 'result'])

/**
 * Lists the prompt lines that declare a pinned extraction schema.
 *
 * @remarks
 * Each pattern admits schema grammar only. A field label holds at most four words and its note at
 * most 60 characters, so no 13-word run of prose fits in a removed line.
 */
export const DECONTAM_DECLARATIONS: readonly RegExp[] = Object.freeze([
	/^Schema: \{"\w+":(?:boolean|number|string|null|"[\w-]+")(?:\|(?:boolean|number|string|null|"[\w-]+"))*(?:,"\w+":(?:boolean|number|string|null|"[\w-]+")(?:\|(?:boolean|number|string|null|"[\w-]+"))*)*\}$/gm,
	/^Schema: \w+=(?:num|bool|str|date|enum\([\w|-]+\))(?:, \w+=(?:num|bool|str|date|enum\([\w|-]+\)))*$/gm,
	/^Fields: \w+=[\w-]+(?: [\w-]+){0,3} \([^()\n]{1,60}\)(?:, \w+=[\w-]+(?: [\w-]+){0,3} \([^()\n]{1,60}\))*$/gm,
])

/**
 * Lists the pinned schemas whose envelope is removed from training and holdout rows.
 *
 * @remarks
 * `orkestrel.tabular-program/v1` transcribes `browser-1b-v3-eval-spec.md` §2.6.2. The other entries
 * describe the row shapes of the sampled feeds, and a `B3` repair envelope that stands in until `v7`
 * pins one.
 */
export const DECONTAM_SCHEMAS: readonly DecontamSchema[] = Object.freeze([
	{
		id: 'orkestrel.tabular-program/v1',
		keys: [
			'$schema',
			'status',
			'steps',
			'result',
			'unit',
			'scale',
			'reason',
			'evidence',
			'id',
			'op',
			'from',
			'to',
			'relation',
			'intent',
			'numerator',
			'denominator',
			'operands',
			'value',
			'source',
			'cell',
			'table',
			'row',
			'column',
			'passage',
			'quote',
			'period',
			'step',
			'purpose',
		],
		literals: {
			status: ['answer', 'abstain'],
			op: ['minus', 'percent_change', 'divide', 'add', 'multiply', 'average', 'lookup'],
			relation: [
				'temporal',
				'reverse_temporal',
				'comparison',
				'part_of_whole',
				'ratio',
				'per_unit',
			],
			intent: ['change', 'decrease', 'magnitude'],
			scale: [
				'ones',
				'thousands',
				'millions',
				'billions',
				'percent',
				'percentage_points',
				'basis_points',
			],
			source: ['cell', 'prose', 'step', 'question', 'intrinsic'],
			purpose: [
				'unity',
				'halving',
				'quarters_per_year',
				'months_per_year',
				'percent_scale',
				'days_per_year',
				'per_thousand',
				'basis_point_scale',
			],
			reason: [
				'missing_cell',
				'ambiguous_period',
				'unit_mismatch',
				'conflicting_rows',
				'undefined_base',
			],
		},
	},
	{
		id: 'finqa-program',
		keys: ['op', 'operands', 'answer', 'abstain'],
		literals: {
			op: ['minus', 'divide', 'add', 'multiply', 'average', 'sum', 'min', 'max', 'extraction_l1'],
		},
	},
	{
		id: 'extraction-record',
		keys: [
			'abstain',
			'reason',
			'serial',
			'reference',
			'draft',
			'length',
			'cargo',
			'pilot',
			'temperature',
			'weight',
			'zone',
			'seal',
			'score',
			'ratio',
			'years',
			'collateral',
			'area',
			'noise',
			'hours',
			'district',
			'bonded',
			'income',
			'deposit',
			'term',
			'insured',
		],
		literals: {
			reason: ['conflict', 'missing'],
			cargo: ['general', 'bulk', 'hazard'],
			zone: ['domestic', 'regional', 'restricted'],
			district: ['industrial', 'commercial', 'historic'],
		},
	},
	{
		id: 'canary.repair-pair',
		keys: ['schema', 'language', 'status', 'path', 'diagnostic', 'code'],
		literals: {
			schema: ['canary.repair-pair'],
			language: ['typescript', 'javascript'],
			status: ['failing', 'repaired'],
		},
	},
])

/** Lists every pinned schema key. */
export const DECONTAM_KEYS: ReadonlySet<string> = new Set(
	DECONTAM_SCHEMAS.flatMap((schema) => schema.keys),
)

/** Lists every pinned literal as `key=literal`. */
export const DECONTAM_LITERALS: ReadonlySet<string> = new Set(
	DECONTAM_SCHEMAS.flatMap((schema) =>
		Object.entries(schema.literals).flatMap(([key, literals]) =>
			literals.map((literal) => `${key}=${literal}`),
		),
	),
)

/**
 * Matches one TypeScript or JavaScript lexical token, comments included.
 *
 * @remarks
 * `>` is always its own token, because a formatter can split a run of closing type brackets.
 */
export const DECONTAM_LEXEME_PATTERN =
	/\/\/[^\n]*|\/\*[^*]*\*+(?:[^/*][^*]*\*+)*\/|"[^"\\\n]*(?:\\[\s\S][^"\\\n]*)*"|'[^'\\\n]*(?:\\[\s\S][^'\\\n]*)*'|`[^`\\]*(?:\\[\s\S][^`\\]*)*`|(?<=(?:^|[=(,:;!&|?{[~+\-*%^]|\breturn|\btypeof|\bcase)\s*)\/(?![*/])(?:\[(?:[^\]\\\n]|\\.)*\]|[^\\/[\n]|\\.)+\/[a-z]*|0[xXbBoO][\da-fA-F_]+n?|\d[\d_]*(?:\.[\d_]+)?(?:[eE][+-]?\d+)?n?|[#@]?[\p{L}_$][\p{L}\p{M}\p{N}_$]*|\.\.\.|===|!==|\*\*=|&&=|\|\|=|\?\?=|=>|==|!=|<=|>=|&&|\|\||\?\?|\?\.|\+\+|--|\+=|-=|\*=|\/=|%=|\*\*|<<|\S/gu

/** Lists the tokens before which a formatter can add or remove a comma. */
export const DECONTAM_CLOSERS: ReadonlySet<string> = new Set([')', ']', '}'])

/** Lists the words that the renamed-code view keeps. */
export const DECONTAM_KEYWORDS: ReadonlySet<string> = new Set([
	'abstract',
	'any',
	'as',
	'asserts',
	'async',
	'await',
	'bigint',
	'boolean',
	'break',
	'case',
	'catch',
	'class',
	'const',
	'continue',
	'debugger',
	'declare',
	'default',
	'delete',
	'do',
	'else',
	'enum',
	'export',
	'extends',
	'false',
	'finally',
	'for',
	'from',
	'function',
	'get',
	'if',
	'implements',
	'import',
	'in',
	'infer',
	'instanceof',
	'interface',
	'is',
	'keyof',
	'let',
	'namespace',
	'never',
	'new',
	'null',
	'number',
	'object',
	'of',
	'override',
	'private',
	'protected',
	'public',
	'readonly',
	'return',
	'satisfies',
	'set',
	'static',
	'string',
	'super',
	'switch',
	'symbol',
	'this',
	'throw',
	'true',
	'try',
	'type',
	'typeof',
	'undefined',
	'unknown',
	'var',
	'void',
	'while',
	'with',
	'yield',
])

/**
 * Lists public identifiers that the rare-identifier rule ignores.
 *
 * @remarks
 * A frozen WebIDL and ECMAScript symbol table replaces this sample at the decontamination lock.
 */
export const DECONTAM_PUBLIC_SYMBOLS: ReadonlySet<string> = new Set([
	'AbortController',
	'AbortSignal',
	'ArrayBuffer',
	'BigInt64Array',
	'CustomEvent',
	'DataView',
	'DocumentFragment',
	'EventTarget',
	'Float32Array',
	'Float64Array',
	'FormData',
	'HTMLElement',
	'IndexedDB',
	'Int32Array',
	'JavaScript',
	'MessageChannel',
	'MutationObserver',
	'ReadableStream',
	'ReadonlyArray',
	'ReferenceError',
	'ResizeObserver',
	'ReturnType',
	'SyntaxError',
	'TextDecoder',
	'TextEncoder',
	'TransformStream',
	'TypeError',
	'TypeScript',
	'URLSearchParams',
	'Uint8Array',
	'WeakMap',
	'WeakSet',
	'WebAssembly',
	'WebSocket',
	'WritableStream',
	'XMLHttpRequest',
	'addEventListener',
	'appendChild',
	'arrayBuffer',
	'classList',
	'className',
	'clearInterval',
	'clearTimeout',
	'cloneNode',
	'createElement',
	'createObjectURL',
	'dispatchEvent',
	'documentElement',
	'encodeURIComponent',
	'findIndex',
	'flatMap',
	'forEach',
	'fromEntries',
	'getAttribute',
	'getElementById',
	'getOwnPropertyNames',
	'getPrototypeOf',
	'getRandomValues',
	'hasOwn',
	'hasOwnProperty',
	'indexOf',
	'innerHTML',
	'insertBefore',
	'isArray',
	'isInteger',
	'isSafeInteger',
	'lastIndexOf',
	'localStorage',
	'matchAll',
	'nodeType',
	'padStart',
	'parentElement',
	'parseFloat',
	'parseInt',
	'preventDefault',
	'querySelector',
	'querySelectorAll',
	'queueMicrotask',
	'randomUUID',
	'removeChild',
	'removeEventListener',
	'replaceAll',
	'requestAnimationFrame',
	'sessionStorage',
	'setAttribute',
	'setInterval',
	'setTimeout',
	'startsWith',
	'endsWith',
	'stopPropagation',
	'structuredClone',
	'textContent',
	'toFixed',
	'toISOString',
	'toLowerCase',
	'toString',
	'toUpperCase',
	'useEffect',
	'useMemo',
	'useState',
	'valueOf',
	'node_modules',
])

/** Fixes the shortest code row the canary samples. */
export const CANARY_CODE_LENGTH = 200

/** Fixes the clean rows the canary draws from each bucket. */
export const CANARY_QUOTAS: Readonly<Record<DecontamBucket, number>> = Object.freeze({
	B3: 334,
	B5: 333,
	B6: 333,
})

/** Fixes the clean rows a run must check. */
export const CANARY_ROWS = 1_000

/** Fixes the clean rows a run must check in each bucket. */
export const CANARY_BUCKET_ROWS = 300

/** Fixes the highest admitted share of clean rows dropped. */
export const CANARY_DROP_LIMIT = 0.01

/** Fixes the synthetic holdout rows built for each bucket. */
export const CANARY_HOLDOUTS = 40

/** Bounds the characters of a sampled source row. */
export const CANARY_TEXT_LIMIT = 100_000

/** Holds the default local data root. */
export const CANARY_ROOT = 'C:/Users/mikes/OrkestrelData'

/** Holds the report path under the data root. */
export const CANARY_REPORT_PATH = 'docs/v31-decontam-canary-report.json'

/**
 * Lists the non-sealed training sources the canary samples, relative to the data root.
 *
 * @remarks
 * The canary opens these files by name and lists no directory.
 */
export const CANARY_SOURCES: readonly DecontamSource[] = Object.freeze([
	{
		bucket: 'B3',
		provenance: 'cache',
		path: 'bucket-cache/clean_github-flagship.cache.jsonl.zst',
		divisor: 4,
	},
	{
		bucket: 'B5',
		provenance: 'feed',
		path: 'feeds/rung2/gate-b1-qwen35-4b-train.jsonl',
		group: 'ticker-',
		divisor: 1,
	},
	{
		bucket: 'B6',
		provenance: 'feed',
		path: 'feeds/v4-64m/scratch-64m-v1-s2-feed.jsonl',
		divisor: 32,
	},
])

/** Lists the syllables that invented canary names are built from. */
export const CANARY_SYLLABLES = Object.freeze([
	'ba',
	'ke',
	'lo',
	'mi',
	'ru',
	'ta',
	've',
	'zo',
	'qui',
	'dra',
	'fen',
	'gol',
	'hix',
	'jun',
	'pel',
	'wos',
] as const)

/** Holds the loan schema declaration that the sampled `B6` feed repeats in its prompts. */
export const CANARY_DECLARATION = [
	'Schema: {"abstain":boolean,"serial":number|null,"reference":number|null,"score":number|null,"ratio":number|null,"years":number|null,"collateral":boolean|null}',
	'Fields: score=Credit score (points), ratio=Debt ratio (percent), years=Operating years (years), collateral=Verified collateral (true if present/confirmed, false if absent/negated)',
].join('\n')

/** Lists the `v3.1` checks this study does not implement, or that no canary can prove. */
export const CANARY_UNVERIFIED: readonly string[] = Object.freeze([
	'MinHash/LSH, entity (CIK and filing), lineage, and semantic checks of spec 1.5 are not implemented here.',
	'The table cell-set check compares one contiguous block of pipe or tab rows exactly; a table with an added, removed, or edited cell, or in another layout, is not matched by it.',
	'No boilerplate allow-list is applied, so the 8-gram and containment rules are stricter than spec 1.5.',
	'Paraphrases are reported and not gated, because text rules cannot catch a rewrite.',
	'An all-lowercase invented symbol without a digit or underscore reads as a prose word and is not matched by the rare-identifier rule.',
	'Sliding alpha-canonical 50-token windows substitute for a full AST view of code.',
])
