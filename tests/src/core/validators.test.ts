import {
	isBootstrapOptions,
	isByteSink,
	isCheckpoint,
	isCheckpointId,
	isCheckpointMode,
	isCheckpointTarget,
	isCorpusSplit,
	isCorrectionCandidate,
	isCorrectionPrompt,
	isFinetuneRow,
	isFinetunerSchedule,
	isFlipWager,
	isFlipWagerOptions,
	isGroundedRecordInput,
	isGroundedRecordReason,
	isMergeGGUFFormat,
	isMinHashOptions,
	isPEFTBundle,
	isPEFTConfig,
	isPrecisionFormat,
	isPreferenceChoice,
	isPreferenceComparison,
	isPreferenceLoss,
	isPreferenceRow,
	isPreferenceState,
	isProvenanceEntry,
	isRewriteRule,
	isRewriteVerification,
	isRowProvenance,
	isShortcutOptions,
	isShortcutRow,
	isThinkCompletionInput,
	isTrainerRow,
	GROUNDED_RECORD_REASONS,
	PREFERENCE_CHOICES,
	PREFERENCE_LOSSES,
	PREFERENCE_STATES,
	REWRITE_RULES,
} from '@src/core'
import { describe, expect, it } from 'vitest'
import { FINETUNE_LOCAL_PROVENANCE } from '../../setup.js'

describe('isTrainerRow', () => {
	it('accepts a record of string state, string label, and optional non-empty string group', () => {
		expect(isTrainerRow({ state: 'user: hi', label: 'chatter' })).toBe(true)
		expect(isTrainerRow({ state: 'user: hi', label: 'chatter', group: 'conv-1' })).toBe(true)
		expect(isTrainerRow({ label: '', state: '' })).toBe(true)
		expect(isTrainerRow(Object.assign(Object.create(null), { state: 's', label: 'l' }))).toBe(true)
		expect(
			isTrainerRow(Object.assign(Object.create(null), { state: 's', label: 'l', group: 'g-1' })),
		).toBe(true)
	})

	it.each([
		['a missing label', { state: 'user: hi' }],
		['a missing state', { label: 'chatter' }],
		['an extra member', { state: 'user: hi', label: 'chatter', id: 7 }],
		['an extra member beside group', { state: 'user: hi', label: 'chatter', group: 'g1', id: 7 }],
		['an empty group', { state: 'user: hi', label: 'chatter', group: '' }],
		['a numeric group', { state: 'user: hi', label: 'chatter', group: 7 }],
		['an undefined group', { state: 'user: hi', label: 'chatter', group: undefined }],
		['a null group', { state: 'user: hi', label: 'chatter', group: null }],
		['a numeric label', { state: 'user: hi', label: 3 }],
		['a null state', { state: null, label: 'chatter' }],
		['an array', ['user: hi', 'chatter']],
		['a string', 'user: hi'],
		['null', null],
		['undefined', undefined],
		['a class instance', new Map([['state', 's']])],
	])('refuses %s', (_, value) => {
		expect(isTrainerRow(value)).toBe(false)
	})

	it('refuses a record whose accessor throws, without throwing', () => {
		const value = Object.defineProperty({ label: 'chatter' }, 'state', {
			enumerable: true,
			get(): string {
				throw new Error('read')
			},
		})
		const grouped = Object.defineProperty({ state: 's', label: 'chatter' }, 'group', {
			enumerable: true,
			get(): string {
				throw new Error('read')
			},
		})
		expect(isTrainerRow(value)).toBe(false)
		expect(isTrainerRow(grouped)).toBe(false)
	})
})

describe('isCheckpointId', () => {
	it.for([
		['alpha', true],
		['run-1.step_10', true],
		['A9_z-0.1', true],
		['console', true],
		['COM0', true],
		['LPT0', true],
		['', false],
		['.hidden', false],
		['..', false],
		['a/b', false],
		['a\\b', false],
		['a\0b', false],
		['with space', false],
		['CON', false],
		['PRN', false],
		['AUX', false],
		['NUL', false],
		['COM1', false],
		['COM9', false],
		['LPT1', false],
		['LPT9', false],
		['nul.step1', false],
		['con.2', false],
		['NuL', false],
		['aux.ckpt', false],
		[42, false],
		[null, false],
	] as const)('classifies checkpoint identifier %o cleanly', ([value, expected]) => {
		expect(isCheckpointId(value)).toBe(expected)
	})
})

describe('isCheckpointMode', () => {
	it.for([
		['adapter', true],
		['section', true],
		['full', false],
		['', false],
		[null, false],
	] as const)('classifies checkpoint mode %o cleanly', ([value, expected]) => {
		expect(isCheckpointMode(value)).toBe(expected)
	})
})

describe('isCheckpointTarget', () => {
	it('accepts a positive two-dimensional target with matching finite single-precision triples', () => {
		expect(
			isCheckpointTarget({
				name: 'blk.0.attn_q.lora_a',
				rows: 2,
				columns: 2,
				parameters: Float32Array.of(0.1, 0.2, 0.3, 0.4),
				first: Float32Array.of(0, 0, 0, 0),
				second: Float32Array.of(0, 0, 0, 0),
			}),
		).toBe(true)
	})

	it.for([
		[
			'empty name',
			{
				name: '',
				rows: 1,
				columns: 2,
				parameters: Float32Array.of(1, 2),
				first: Float32Array.of(0, 0),
				second: Float32Array.of(0, 0),
			},
		],
		[
			'nul byte in name',
			{
				name: 'a\0b',
				rows: 1,
				columns: 2,
				parameters: Float32Array.of(1, 2),
				first: Float32Array.of(0, 0),
				second: Float32Array.of(0, 0),
			},
		],
		[
			'zero rows',
			{
				name: 't',
				rows: 0,
				columns: 2,
				parameters: Float32Array.of(),
				first: Float32Array.of(),
				second: Float32Array.of(),
			},
		],
		[
			'length mismatch',
			{
				name: 't',
				rows: 1,
				columns: 2,
				parameters: Float32Array.of(1),
				first: Float32Array.of(0, 0),
				second: Float32Array.of(0, 0),
			},
		],
		[
			'float64 parameters',
			{
				name: 't',
				rows: 1,
				columns: 2,
				parameters: Float64Array.of(1, 2),
				first: Float32Array.of(0, 0),
				second: Float32Array.of(0, 0),
			},
		],
		[
			'non-finite moment',
			{
				name: 't',
				rows: 1,
				columns: 2,
				parameters: Float32Array.of(1, 2),
				first: Float32Array.of(Number.NaN, 0),
				second: Float32Array.of(0, 0),
			},
		],
		[
			'extra field',
			{
				name: 't',
				rows: 1,
				columns: 2,
				parameters: Float32Array.of(1, 2),
				first: Float32Array.of(0, 0),
				second: Float32Array.of(0, 0),
				extra: 1,
			},
		],
		['null value', null],
	] as const)('refuses invalid checkpoint target %s', ([, candidate]) => {
		expect(isCheckpointTarget(candidate)).toBe(false)
	})

	it('refuses a target whose accessor throws, without throwing', () => {
		const value = Object.defineProperty(
			{
				rows: 1,
				columns: 1,
				parameters: Float32Array.of(1),
				first: Float32Array.of(0),
				second: Float32Array.of(0),
			},
			'name',
			{
				enumerable: true,
				get(): string {
					throw new Error('read')
				},
			},
		)
		expect(isCheckpointTarget(value)).toBe(false)
	})

	it.for([
		['one expert', 1, 6],
		['two experts', 2, 12],
		['four experts', 4, 24],
	] as const)(
		'accepts a 3D target of %s whose triples hold experts * rows * columns values',
		([, experts, length]) => {
			expect(
				isCheckpointTarget({
					name: 'blk.0.ffn_gate_exps.weight.lora_a',
					rows: 2,
					columns: 3,
					experts,
					parameters: Float32Array.from({ length }, (_, index) => Math.fround(index * 0.1)),
					first: new Float32Array(length),
					second: new Float32Array(length),
				}),
			).toBe(true)
		},
	)

	it.for([
		['zero experts', 0, 6],
		['negative experts', -2, 12],
		['fractional experts', 1.5, 9],
		['NaN experts', Number.NaN, 6],
		['infinite experts', Number.POSITIVE_INFINITY, 6],
		['string experts', '2', 12],
		['null experts', null, 6],
		['explicit undefined experts', undefined, 6],
		['a 2D length beside two experts', 2, 6],
		['a 3D length beside one expert', 1, 12],
		['an unsafe expert total', 2 ** 52, 6],
	] as const)('refuses a 3D target with %s', ([, experts, length]) => {
		expect(
			isCheckpointTarget({
				name: 'blk.0.ffn_gate_exps.weight.lora_a',
				rows: 2,
				columns: 3,
				experts,
				parameters: new Float32Array(length),
				first: new Float32Array(length),
				second: new Float32Array(length),
			}),
		).toBe(false)
	})

	it('refuses a 3D target whose moment alone misses the expert-stacked length', () => {
		expect(
			isCheckpointTarget({
				name: 'blk.0.ffn_down_exps.weight.lora_b',
				rows: 2,
				columns: 3,
				experts: 2,
				parameters: new Float32Array(12),
				first: new Float32Array(12),
				second: new Float32Array(6),
			}),
		).toBe(false)
	})

	it('refuses an experts accessor that throws, without throwing', () => {
		const value = Object.defineProperty(
			{
				name: 'blk.0.ffn_up_exps.weight.lora_a',
				rows: 1,
				columns: 2,
				parameters: new Float32Array(4),
				first: new Float32Array(4),
				second: new Float32Array(4),
			},
			'experts',
			{
				enumerable: true,
				get(): number {
					throw new Error('read')
				},
			},
		)
		expect(isCheckpointTarget(value)).toBe(false)
	})
})

describe('isCheckpoint', () => {
	const baseTarget = {
		name: 'blk.0.attn_q.lora_a',
		rows: 1,
		columns: 2,
		parameters: Float32Array.of(0.1, 0.2),
		first: Float32Array.of(0, 0),
		second: Float32Array.of(0, 0),
	}
	const validCheckpoint = {
		mode: 'adapter' as const,
		base: 'a'.repeat(64),
		dataset: 'b'.repeat(64),
		step: 3,
		epoch: 1,
		cursor: 6,
		seed: 19,
		rng: 19,
		config: { rate: 0.01 },
		targets: [baseTarget],
	}

	it('accepts valid checkpoints with omitted or non-negative integer fold', () => {
		expect(isCheckpoint(validCheckpoint)).toBe(true)
		expect(isCheckpoint({ ...validCheckpoint, mode: 'section', fold: 0 })).toBe(true)
	})

	it('accepts a checkpoint mixing 2D and 3D targets and refuses one whose 3D target drops experts', () => {
		const stackedTarget = {
			name: 'blk.0.ffn_gate_exps.weight.lora_a',
			rows: 1,
			columns: 2,
			experts: 2,
			parameters: Float32Array.of(0.1, 0.2, 0.3, 0.4),
			first: new Float32Array(4),
			second: new Float32Array(4),
		}
		const { experts: _experts, ...flattened } = stackedTarget
		expect(isCheckpoint({ ...validCheckpoint, targets: [baseTarget, stackedTarget] })).toBe(true)
		expect(isCheckpoint({ ...validCheckpoint, targets: [baseTarget, flattened] })).toBe(false)
	})

	it.for([
		['explicit undefined fold', { ...validCheckpoint, fold: undefined }],
		['negative fold', { ...validCheckpoint, fold: -1 }],
		['fractional fold', { ...validCheckpoint, fold: 0.5 }],
		['negative step', { ...validCheckpoint, step: -1 }],
		['fractional epoch', { ...validCheckpoint, epoch: 1.5 }],
		['negative cursor', { ...validCheckpoint, cursor: -1 }],
		['non-finite seed', { ...validCheckpoint, seed: Number.POSITIVE_INFINITY }],
		['out-of-range rng', { ...validCheckpoint, rng: 0x1_0000_0000 }],
		['malformed base digest', { ...validCheckpoint, base: 'xyz' }],
		['malformed dataset digest', { ...validCheckpoint, dataset: '0'.repeat(63) }],
		['unknown mode', { ...validCheckpoint, mode: 'full' }],
		['empty targets', { ...validCheckpoint, targets: [] }],
		['duplicate target names', { ...validCheckpoint, targets: [baseTarget, baseTarget] }],
		['extra property', { ...validCheckpoint, extra: true }],
	] as const)('refuses checkpoint with %s', ([, candidate]) => {
		expect(isCheckpoint(candidate)).toBe(false)
	})

	it('refuses a checkpoint whose accessor throws, without throwing', () => {
		const value = Object.defineProperty({ ...validCheckpoint }, 'mode', {
			enumerable: true,
			get(): string {
				throw new Error('read')
			},
		})
		expect(isCheckpoint(value)).toBe(false)
	})
})

describe('isPEFTConfig', () => {
	const validConfig = {
		peft_type: 'LORA',
		r: 4,
		lora_alpha: 8,
		target_modules: ['q_proj', 'v_proj'],
		bias: 'none',
		use_rslora: false,
		use_dora: false,
		task_type: 'CAUSAL_LM',
	}

	it('accepts valid standard LoRA configurations with or without optional fields', () => {
		expect(isPEFTConfig(validConfig)).toBe(true)
		expect(
			isPEFTConfig({
				peft_type: 'LORA',
				r: 2,
				lora_alpha: 4,
				target_modules: ['q_proj'],
				bias: 'none',
			}),
		).toBe(true)
	})

	it.for([
		['non-object', 'LORA'],
		['non-LoRA peft_type', { ...validConfig, peft_type: 'IA3' }],
		['use_rslora enabled', { ...validConfig, use_rslora: true }],
		['use_dora enabled', { ...validConfig, use_dora: true }],
		['non-none bias', { ...validConfig, bias: 'all' }],
		['zero rank', { ...validConfig, r: 0 }],
		['non-positive alpha', { ...validConfig, lora_alpha: 0 }],
		['empty target_modules', { ...validConfig, target_modules: [] }],
		['non-string task_type', { ...validConfig, task_type: 7 }],
	] as const)('refuses PEFT configuration with %s', ([, candidate]) => {
		expect(isPEFTConfig(candidate)).toBe(false)
	})
})

describe('isPEFTBundle', () => {
	it('accepts a valid PEFT bundle and refuses malformed shapes', () => {
		const config = {
			peft_type: 'LORA',
			r: 4,
			lora_alpha: 8,
			target_modules: ['q_proj'],
			bias: 'none',
		}
		expect(isPEFTBundle({ config, weights: new Uint8Array(8) })).toBe(true)
		expect(isPEFTBundle({ config, weights: 'not-bytes' })).toBe(false)
		expect(isPEFTBundle({ config: { ...config, bias: 'all' }, weights: new Uint8Array(8) })).toBe(
			false,
		)
	})
})

describe('isMergeGGUFFormat', () => {
	it('accepts F32, BF16, Q8_0, and Q4_K and refuses other formats', () => {
		expect(isMergeGGUFFormat('F32')).toBe(true)
		expect(isMergeGGUFFormat('BF16')).toBe(true)
		expect(isMergeGGUFFormat('Q8_0')).toBe(true)
		expect(isMergeGGUFFormat('Q4_K')).toBe(true)
		expect(isMergeGGUFFormat('F16')).toBe(false)
		expect(isMergeGGUFFormat('Q5_0')).toBe(false)
		expect(isMergeGGUFFormat('Q6_K')).toBe(false)
		expect(isMergeGGUFFormat(null)).toBe(false)
	})
})

describe('isPrecisionFormat', () => {
	it('accepts BF16, Q8_0, and Q4_K_M and refuses other formats', () => {
		expect(isPrecisionFormat('BF16')).toBe(true)
		expect(isPrecisionFormat('Q8_0')).toBe(true)
		expect(isPrecisionFormat('Q4_K_M')).toBe(true)
		expect(isPrecisionFormat('F32')).toBe(false)
		expect(isPrecisionFormat('Q4_K')).toBe(false)
		expect(isPrecisionFormat(null)).toBe(false)
	})
})

describe('isByteSink', () => {
	it('accepts objects implementing write and close with optional abort and refuses invalid values', () => {
		expect(isByteSink({ write() {}, close() {} })).toBe(true)
		expect(isByteSink({ write() {}, close() {}, abort() {} })).toBe(true)
		expect(isByteSink({ write() {}, close() {}, abort: 'bad' })).toBe(false)
		expect(isByteSink({ write() {} })).toBe(false)
		expect(isByteSink(null)).toBe(false)
	})
})

describe('isFinetunerSchedule', () => {
	it.for([
		['cosine', true],
		['constant', true],
		['linear', false],
		['', false],
		[null, false],
	] as const)('classifies fine-tuner schedule %o cleanly', ([value, expected]) => {
		expect(isFinetunerSchedule(value)).toBe(expected)
	})
})

describe('isFinetuneRow', () => {
	const provenance = {
		source: 'local',
		licence: 'MIT',
		generator: 'human',
		date: '2026-12-01',
		digest: '0'.repeat(64),
	}

	it('accepts prompt+completion and messages+completion rows with optional group and label', () => {
		expect(isFinetuneRow({ prompt: 'Q:', completion: ' A', provenance })).toBe(true)
		expect(
			isFinetuneRow({
				messages: [{ role: 'user', content: 'hi' }],
				completion: 'hello',
				group: 'g1',
				label: 'admit',
				provenance,
			}),
		).toBe(true)
	})

	it.for([
		['missing completion', { prompt: 'Q:', provenance }],
		['missing provenance', { prompt: 'Q:', completion: ' A' }],
		[
			'both prompt and messages',
			{ prompt: 'Q:', messages: [{ role: 'user', content: 'hi' }], completion: 'A', provenance },
		],
		['neither prompt nor messages', { completion: 'A', provenance }],
		['empty messages', { messages: [], completion: 'A', provenance }],
		['non-record message', { messages: ['hi'], completion: 'A', provenance }],
		['empty group', { prompt: 'Q:', completion: 'A', group: '', provenance }],
		['empty label', { prompt: 'Q:', completion: 'A', label: '', provenance }],
		['extra property', { prompt: 'Q:', completion: 'A', provenance, extra: 1 }],
		['null', null],
	] as const)('refuses invalid fine-tune row with %s', ([, candidate]) => {
		expect(isFinetuneRow(candidate)).toBe(false)
	})
})

describe('isFlipWagerOptions', () => {
	it('accepts an empty record and every in-range combination of rate, alpha, and batch', () => {
		expect(isFlipWagerOptions({})).toBe(true)
		expect(isFlipWagerOptions({ rate: 0.01875 })).toBe(true)
		expect(isFlipWagerOptions({ rate: 0.01875, alpha: 0.05, batch: 8 })).toBe(true)
		expect(isFlipWagerOptions({ alpha: 0.999, batch: 1 })).toBe(true)
		expect(isFlipWagerOptions(Object.assign(Object.create(null), { batch: 3 }))).toBe(true)
	})

	it.for([
		['a zero rate', { rate: 0 }],
		['a rate of one', { rate: 1 }],
		['a negative rate', { rate: -0.1 }],
		['a NaN rate', { rate: Number.NaN }],
		['an infinite rate', { rate: Number.POSITIVE_INFINITY }],
		['a string rate', { rate: '0.1' }],
		['a zero alpha', { alpha: 0 }],
		['an alpha of one', { alpha: 1 }],
		['a zero batch', { batch: 0 }],
		['a fractional batch', { batch: 1.5 }],
		['a negative batch', { batch: -2 }],
		['an unknown member', { rate: 0.1, early: true }],
		['an array', [0.1]],
		['null', null],
		['a number', 0.1],
	] as const)('refuses %s', ([, candidate]) => {
		expect(isFlipWagerOptions(candidate)).toBe(false)
	})

	it('refuses a record whose accessor throws, without throwing', () => {
		const value = Object.defineProperty({ alpha: 0.05 }, 'rate', {
			enumerable: true,
			get(): number {
				throw new Error('read')
			},
		})
		expect(isFlipWagerOptions(value)).toBe(false)
	})
})

describe('isFlipWager', () => {
	it('accepts a fresh, a running, and a rejected wager state', () => {
		expect(isFlipWager({ rows: 0, negative: 0, evidence: 0, rejected: false })).toBe(true)
		expect(isFlipWager({ rows: 9, negative: 2, evidence: -0.4, rejected: false })).toBe(true)
		expect(isFlipWager({ rows: 12, negative: 12, evidence: 3.2, rejected: true })).toBe(true)
		expect(
			isFlipWager(
				Object.assign(Object.create(null), {
					rows: 3,
					negative: 1,
					evidence: 0.1,
					rejected: false,
				}),
			),
		).toBe(true)
	})

	it.for([
		['a missing member', { rows: 1, negative: 0, evidence: 0 }],
		['an extra member', { rows: 1, negative: 0, evidence: 0, rejected: false, rate: 0.1 }],
		['negative flips above rows', { rows: 1, negative: 2, evidence: 0, rejected: false }],
		['negative rows', { rows: -1, negative: 0, evidence: 0, rejected: false }],
		['negative flips below zero', { rows: 2, negative: -1, evidence: 0, rejected: false }],
		['fractional rows', { rows: 1.5, negative: 0, evidence: 0, rejected: false }],
		['a NaN evidence', { rows: 1, negative: 0, evidence: Number.NaN, rejected: false }],
		[
			'an infinite evidence',
			{ rows: 1, negative: 0, evidence: Number.POSITIVE_INFINITY, rejected: false },
		],
		['a numeric rejected flag', { rows: 1, negative: 0, evidence: 0, rejected: 0 }],
		['an array', [0, 0, 0, false]],
		['null', null],
	] as const)('refuses %s', ([, candidate]) => {
		expect(isFlipWager(candidate)).toBe(false)
	})

	it('refuses a state whose accessor throws, without throwing', () => {
		const value = Object.defineProperty({ rows: 1, negative: 0, rejected: false }, 'evidence', {
			enumerable: true,
			get(): number {
				throw new Error('read')
			},
		})
		expect(isFlipWager(value)).toBe(false)
	})
})

describe('isRowProvenance', () => {
	const validProvenance = {
		source: 'local-finqa',
		licence: 'CC-BY-4.0',
		generator: 'orkestrel-local',
		date: '2026-12-03',
		digest: '0'.repeat(64),
	}

	it('accepts a complete provenance record and null-prototype copy', () => {
		expect(isRowProvenance(validProvenance)).toBe(true)
		expect(isRowProvenance(Object.assign(Object.create(null), validProvenance))).toBe(true)
	})

	it.for([
		['a missing field', { ...validProvenance, digest: undefined }],
		['a blank source', { ...validProvenance, source: '   ' }],
		['an extra field', { ...validProvenance, extra: 'x' }],
		['a non-string date', { ...validProvenance, date: 2026 }],
		['null', null],
	] as const)('refuses provenance with %s', ([, candidate]) => {
		expect(isRowProvenance(candidate)).toBe(false)
	})

	it('refuses a provenance record whose accessor throws without throwing', () => {
		const throwing = Object.defineProperty({ ...validProvenance }, 'source', {
			enumerable: true,
			get(): string {
				throw new Error('read')
			},
		})
		expect(isRowProvenance(throwing)).toBe(false)
	})
})

describe('isProvenanceEntry', () => {
	const provenance = {
		source: 'local-finqa',
		licence: 'CC-BY-4.0',
		generator: 'orkestrel-local',
		date: '2026-12-03',
		digest: '0'.repeat(64),
	}

	it('accepts a non-negative integer index paired with valid provenance', () => {
		expect(isProvenanceEntry({ index: 0, provenance })).toBe(true)
		expect(isProvenanceEntry({ index: 42, provenance })).toBe(true)
	})

	it.for([
		['negative index', { index: -1, provenance }],
		['fractional index', { index: 1.5, provenance }],
		['invalid provenance', { index: 0, provenance: { ...provenance, source: '' } }],
		['extra member', { index: 0, provenance, note: 'x' }],
		['null', null],
	] as const)('refuses provenance entry with %s', ([, candidate]) => {
		expect(isProvenanceEntry(candidate)).toBe(false)
	})
})

describe('isMinHashOptions', () => {
	it('accepts empty and populated valid MinHash options', () => {
		expect(isMinHashOptions({})).toBe(true)
		expect(isMinHashOptions({ shingle: 5, permutations: 64, seed: 7 })).toBe(true)
	})

	it.for([
		['zero shingle', { shingle: 0 }],
		['fractional permutations', { permutations: 8.5 }],
		['negative seed', { seed: -1 }],
		['overflow seed', { seed: 0x1_0000_0000 }],
		['extra field', { shingle: 5, bands: 16 }],
		['null', null],
	] as const)('refuses MinHash options with %s', ([, candidate]) => {
		expect(isMinHashOptions(candidate)).toBe(false)
	})
})

describe('isBootstrapOptions', () => {
	it('accepts empty and valid cluster bootstrap options', () => {
		expect(isBootstrapOptions({})).toBe(true)
		expect(
			isBootstrapOptions({
				groups: ['g-1', undefined, 'g-2'],
				resamples: 500,
				confidence: 0.95,
				seed: 3,
				permutations: 250,
			}),
		).toBe(true)
	})

	it.for([
		['empty group string', { groups: [''] }],
		['numeric group entry', { groups: [1] }],
		['zero resamples', { resamples: 0 }],
		['confidence at one', { confidence: 1 }],
		['confidence at zero', { confidence: 0 }],
		['NaN confidence', { confidence: Number.NaN }],
		['negative seed', { seed: -1 }],
		['zero permutations', { permutations: 0 }],
		['extra member', { resamples: 10, extra: true }],
		['null', null],
	] as const)('refuses bootstrap options with %s', ([, candidate]) => {
		expect(isBootstrapOptions(candidate)).toBe(false)
	})
})

describe('isCorrectionPrompt', () => {
	it('accepts prompt-based and message-based correction prompts with optional group and label', () => {
		expect(isCorrectionPrompt({ prompt: 'user: Add 1 and 2.\nassistant: ' })).toBe(true)
		expect(
			isCorrectionPrompt({
				messages: [{ role: 'user', content: 'Add 1 and 2.' }],
				group: 'case-1',
				label: 'math',
			}),
		).toBe(true)
	})

	it.for([
		['neither prompt nor messages', { group: 'case-1' }],
		['both prompt and messages', { prompt: 'hi', messages: [{ role: 'user', content: 'hi' }] }],
		['empty messages array', { messages: [] }],
		['empty group', { prompt: 'hi', group: '' }],
		['empty label', { prompt: 'hi', label: '' }],
		['extra member', { prompt: 'hi', completion: '3' }],
		['null', null],
	] as const)('refuses correction prompt with %s', ([, candidate]) => {
		expect(isCorrectionPrompt(candidate)).toBe(false)
	})
})

describe('isCorrectionCandidate', () => {
	const provenance = {
		source: 'local-correction',
		licence: 'MIT',
		generator: 'orkestrel-local',
		date: '2026-12-03',
		digest: '1'.repeat(64),
	}

	it('accepts candidates with valid index, completion, and optional provenance', () => {
		expect(isCorrectionCandidate({ index: 0, completion: '3' })).toBe(true)
		expect(isCorrectionCandidate({ index: 2, completion: '3', provenance })).toBe(true)
	})

	it.for([
		['negative index', { index: -1, completion: '3' }],
		['non-string completion', { index: 0, completion: 3 }],
		['malformed provenance', { index: 0, completion: '3', provenance: { source: '' } }],
		['extra member', { index: 0, completion: '3', score: 1 }],
		['null', null],
	] as const)('refuses correction candidate with %s', ([, candidate]) => {
		expect(isCorrectionCandidate(candidate)).toBe(false)
	})
})

describe('Wave 3B preference & rewrite validators', () => {
	it('validates rewrite rules, verifications, preference rows, comparisons, losses, states, and rejected rows', () => {
		for (const rule of REWRITE_RULES) expect(isRewriteRule(rule)).toBe(true)
		expect(isRewriteRule('opening')).toBe(false)

		expect(isRewriteVerification({ passed: true, unexpected: 0 })).toBe(true)
		expect(isRewriteVerification({ passed: true, unexpected: -1 })).toBe(false)
		expect(isRewriteVerification({ passed: 'yes', unexpected: 0 })).toBe(false)

		for (const choice of PREFERENCE_CHOICES) expect(isPreferenceChoice(choice)).toBe(true)
		expect(isPreferenceChoice('third')).toBe(false)

		for (const loss of PREFERENCE_LOSSES) expect(isPreferenceLoss(loss)).toBe(true)
		expect(isPreferenceLoss('dpo')).toBe(false)

		for (const state of PREFERENCE_STATES) expect(isPreferenceState(state)).toBe(true)
		expect(isPreferenceState('unknown')).toBe(false)

		const row = {
			context: 'Account: Credit score is 700.',
			first: 'Loan approval holds because credit score is 700.',
			second: 'Loan approval passes with credit score 700.',
			choice: 'first',
			group: 'loan-001',
			provenance: FINETUNE_LOCAL_PROVENANCE,
		}
		expect(isPreferenceRow(row)).toBe(true)
		expect(isPreferenceRow({ ...row, context: '   ' })).toBe(false)
		expect(isPreferenceRow({ ...row, second: row.first })).toBe(false)

		expect(
			isPreferenceComparison({ forward: 0.8, reverse: 0.2, choice: 'first', lengths: [10, 14] }),
		).toBe(true)
		expect(
			isPreferenceComparison({ forward: 1.2, reverse: 0.2, choice: 'first', lengths: [10, 14] }),
		).toBe(false)

		expect(
			isFinetuneRow({
				prompt: 'Context:',
				completion: ' A',
				rejected: ' B',
				provenance: FINETUNE_LOCAL_PROVENANCE,
			}),
		).toBe(true)
		expect(
			isFinetuneRow({
				prompt: 'Context:',
				completion: ' A',
				rejected: 42,
				provenance: FINETUNE_LOCAL_PROVENANCE,
			}),
		).toBe(false)
	})
})

describe('Horizon 1 corpus, shortcut, think-trace, and grounding validators', () => {
	it('validates ShortcutRow records and refuses inherited or malformed inputs without throwing', () => {
		expect(isShortcutRow({ text: 'Morning log holds 11.2 m.', positive: false })).toBe(true)
		expect(
			isShortcutRow({ text: 'Audit log reads 9.4 m.', positive: true, group: 'matched' }),
		).toBe(true)
		expect(isShortcutRow({ text: '', positive: false })).toBe(true)

		expect(isShortcutRow(null)).toBe(false)
		expect(isShortcutRow(['text'])).toBe(false)
		expect(isShortcutRow({ text: 'ok' })).toBe(false)
		expect(isShortcutRow({ positive: true })).toBe(false)
		expect(isShortcutRow({ text: 12, positive: false })).toBe(false)
		expect(isShortcutRow({ text: 'ok', positive: 'true' })).toBe(false)
		expect(isShortcutRow({ text: 'ok', positive: true, group: '' })).toBe(false)
		expect(isShortcutRow({ text: 'ok', positive: true, group: '   ' })).toBe(false)
		expect(isShortcutRow({ text: 'ok', positive: true, group: undefined })).toBe(false)
		expect(isShortcutRow({ text: 'ok', positive: true, extra: 1 })).toBe(false)
		expect(isShortcutRow(Object.create({ text: 'a', positive: true }))).toBe(false)
		expect(
			isShortcutRow(Object.assign(Object.create({ group: 'x' }), { text: 'a', positive: true })),
		).toBe(false)
		expect(isShortcutRow(Object.assign(Object.create(null), { text: 'a', positive: true }))).toBe(
			true,
		)
		const throwingGetter = Object.defineProperty({ text: 'a', positive: true }, 'group', {
			enumerable: true,
			get(): string {
				throw new Error('boom')
			},
		})
		expect(isShortcutRow(throwingGetter)).toBe(false)
		const throwingProxy = new Proxy(
			{ text: 'a', positive: true },
			{
				getOwnPropertyDescriptor(): never {
					throw new Error('proxy-boom')
				},
			},
		)
		expect(isShortcutRow(throwingProxy)).toBe(false)
	})

	it('validates ShortcutOptions records across valid bounds and refusals', () => {
		expect(isShortcutOptions({})).toBe(true)
		expect(isShortcutOptions({ steps: 300, rate: 0.25, penalty: 0, ceiling: 0.65, top: 0 })).toBe(
			true,
		)
		expect(isShortcutOptions({ steps: 1, rate: 0.1, penalty: 0.01, ceiling: 1, top: 8 })).toBe(true)

		for (const candidate of [
			null,
			'options',
			{ steps: 0 },
			{ steps: 1.5 },
			{ steps: undefined },
			{ rate: 0 },
			{ rate: -0.1 },
			{ rate: Number.POSITIVE_INFINITY },
			{ penalty: -0.01 },
			{ penalty: Number.NaN },
			{ ceiling: -0.01 },
			{ ceiling: 1.01 },
			{ ceiling: Number.NaN },
			{ top: -1 },
			{ top: 1.2 },
			{ extra: true },
		]) {
			expect(isShortcutOptions(candidate)).toBe(false)
		}
		const throwing = Object.defineProperty({}, 'steps', {
			enumerable: true,
			get(): number {
				throw new Error('steps-boom')
			},
		})
		expect(isShortcutOptions(throwing)).toBe(false)
	})

	it('validates ThinkCompletionInput records and refuses malformed traces or options', () => {
		expect(isThinkCompletionInput({ trace: 'conflict: none', answer: '{"abstain":false}' })).toBe(
			true,
		)
		expect(
			isThinkCompletionInput({
				trace: ['step: check', 'conflict: none'],
				answer: '{"abstain":false}',
				open: true,
				separator: '\n',
			}),
		).toBe(true)

		for (const candidate of [
			null,
			{ trace: 'a' },
			{ answer: '{}' },
			{ trace: '   ', answer: '{}' },
			{ trace: [], answer: '{}' },
			{ trace: ['ok', '  '], answer: '{}' },
			{ trace: 'ok', answer: '   ' },
			{ trace: 'ok', answer: '{}', open: undefined },
			{ trace: 'ok', answer: '{}', open: 'true' },
			{ trace: 'ok', answer: '{}', separator: '' },
			{ trace: 'ok', answer: '{}', extra: 1 },
		]) {
			expect(isThinkCompletionInput(candidate)).toBe(false)
		}
		const throwing = Object.defineProperty({ answer: '{}' }, 'trace', {
			enumerable: true,
			get(): string {
				throw new Error('trace-boom')
			},
		})
		expect(isThinkCompletionInput(throwing)).toBe(false)
	})

	it('validates GroundedRecordReason and GroundedRecordInput without throwing', () => {
		for (const reason of GROUNDED_RECORD_REASONS) {
			expect(isGroundedRecordReason(reason)).toBe(true)
		}
		expect(isGroundedRecordReason('other')).toBe(false)
		expect(isGroundedRecordReason(null)).toBe(false)

		expect(
			isGroundedRecordInput({
				candidate: { abstain: false, draft: 11.2 },
				source: [11.2],
				fields: ['draft'],
			}),
		).toBe(true)
		expect(
			isGroundedRecordInput({
				candidate: { skip: true, draft: null },
				source: [],
				fields: ['draft'],
				flag: 'skip',
				tolerance: 0,
				counted: true,
			}),
		).toBe(true)

		for (const candidate of [
			null,
			{ candidate: {}, source: [1] },
			{ candidate: 'bad', source: [1], fields: ['a'] },
			{ candidate: {}, source: [Number.NaN], fields: ['a'] },
			{ candidate: {}, source: [1], fields: [''] },
			{ candidate: {}, source: [1], fields: ['a'], flag: '   ' },
			{ candidate: {}, source: [1], fields: ['a'], flag: undefined },
			{ candidate: {}, source: [1], fields: ['a'], tolerance: -1 },
			{ candidate: {}, source: [1], fields: ['a'], tolerance: Number.POSITIVE_INFINITY },
			{ candidate: {}, source: [1], fields: ['a'], counted: 'true' },
			{ candidate: {}, source: [1], fields: ['a'], extra: 1 },
		]) {
			expect(isGroundedRecordInput(candidate)).toBe(false)
		}
		const throwing = Object.defineProperty({ source: [1], fields: ['a'] }, 'candidate', {
			enumerable: true,
			get(): Record<string, unknown> {
				throw new Error('candidate-boom')
			},
		})
		expect(isGroundedRecordInput(throwing)).toBe(false)
	})

	it('validates CorpusSplit records including optional examples and throwing accessors', () => {
		expect(isCorpusSplit({ name: 'seen', texts: ['Vessel passage.'] })).toBe(true)
		expect(
			isCorpusSplit({
				name: 'unseen',
				texts: [],
				examples: [{ text: 'Harbor note.', positive: false, group: 'clean' }],
			}),
		).toBe(true)

		for (const candidate of [
			null,
			{ texts: [] },
			{ name: 'seen' },
			{ name: '   ', texts: ['a'] },
			{ name: 'seen', texts: [12] },
			{ name: 'seen', texts: ['a'], examples: undefined },
			{ name: 'seen', texts: ['a'], examples: [{ text: 'a', positive: 'yes' }] },
			{ name: 'seen', texts: ['a'], extra: true },
		]) {
			expect(isCorpusSplit(candidate)).toBe(false)
		}
		const throwing = Object.defineProperty({ name: 'seen' }, 'texts', {
			enumerable: true,
			get(): string[] {
				throw new Error('texts-boom')
			},
		})
		expect(isCorpusSplit(throwing)).toBe(false)
	})
})
