import { isRecord } from '@orkestrel/contract'
import { createIndexedDBDatabase } from '@orkestrel/indexeddb'
import { isInferError, MemorySource } from '@orkestrel/infer'
import { captureError, captureProduction, requireValue, waitForDelay } from '@orkestrel/test'
import { createIndexedDBCheckpointStore, IndexedDBCheckpointStore } from '@src/browser'
import { buildCheckpointGGUF, readCheckpointGGUF } from '@src/core'
import { describe, expect, it } from 'vitest'
import { extractCode } from '../../../setup.js'

const BASE_DIGEST = 'a'.repeat(64)
const DATASET_DIGEST = 'b'.repeat(64)

describe('IndexedDBCheckpointStore', () => {
	it('refuses invalid options, blank database names, and unavailable IndexedDB cleanly', () => {
		const badOptions = captureError(() => Reflect.construct(IndexedDBCheckpointStore, ['bad']))
		const extraOption = captureError(() =>
			Reflect.construct(IndexedDBCheckpointStore, [JSON.parse('{"extra":"x"}')]),
		)
		const throwingGetter = Object.defineProperty({}, 'name', {
			enumerable: true,
			get(): string {
				throw new Error('getter threw')
			},
		})
		const getterError = captureError(() =>
			Reflect.construct(IndexedDBCheckpointStore, [throwingGetter]),
		)
		const blankName = captureError(() => new IndexedDBCheckpointStore({ name: '   ' }))
		const descriptor = requireValue(Object.getOwnPropertyDescriptor(globalThis, 'indexedDB'))
		Reflect.defineProperty(globalThis, 'indexedDB', {
			configurable: true,
			value: undefined,
		})
		try {
			const missingHost = captureError(() => new IndexedDBCheckpointStore())
			expect([
				isInferError(badOptions) && badOptions.code,
				isInferError(extraOption) && extraOption.code,
				isInferError(getterError) && getterError.code,
				isInferError(blankName) && blankName.code,
				isInferError(missingHost) && missingHost.code,
			]).toStrictEqual(['ARGUMENT', 'ARGUMENT', 'ARGUMENT', 'ARGUMENT', 'HOST'])
		} finally {
			Reflect.defineProperty(globalThis, 'indexedDB', descriptor)
		}
	})

	it('saves, checks, loads, lists, removes, and clears checkpoints in real IndexedDB', async () => {
		const store = createIndexedDBCheckpointStore({
			name: `train-idb-unit-${crypto.randomUUID()}`,
		})
		try {
			expect(await store.has('step-1')).toBe(false)
			expect(await store.load('step-1')).toBeUndefined()
			expect(await store.list()).toStrictEqual([])
			await store.remove('step-1')

			const target = {
				name: 'blk.0.attn_q.lora_a',
				rows: 1,
				columns: 2,
				parameters: Float32Array.of(0.5, -0.25),
				first: Float32Array.of(0.01, -0.02),
				second: Float32Array.of(0.001, 0.002),
			}
			const firstBytes = buildCheckpointGGUF({
				mode: 'adapter',
				base: BASE_DIGEST,
				dataset: DATASET_DIGEST,
				step: 1,
				epoch: 0,
				cursor: 2,
				seed: 7,
				rng: 7,
				config: { rate: 0.01 },
				targets: [target],
			})
			const secondBytes = buildCheckpointGGUF({
				mode: 'section',
				base: BASE_DIGEST,
				dataset: DATASET_DIGEST,
				step: 2,
				epoch: 0,
				cursor: 4,
				seed: 7,
				rng: 9,
				fold: 1,
				config: { rate: 0.01 },
				targets: [target],
			})

			await store.save({ id: 'beta', bytes: secondBytes })
			await store.save({ id: 'alpha', bytes: firstBytes })
			expect(await store.has('alpha')).toBe(true)
			expect(await store.list()).toStrictEqual(['alpha', 'beta'])

			const loaded = await store.load('alpha')
			expect(loaded?.id).toBe('alpha')
			expect(loaded?.bytes).toStrictEqual(firstBytes)
			const decoded = await readCheckpointGGUF(new MemorySource(loaded?.bytes ?? new Uint8Array(0)))
			expect(decoded.step).toBe(1)

			await store.save({ id: 'alpha', bytes: secondBytes })
			expect((await store.load('alpha'))?.bytes).toStrictEqual(secondBytes)

			await store.remove('alpha')
			expect(await store.has('alpha')).toBe(false)
			expect(await store.list()).toStrictEqual(['beta'])

			await store.clear()
			expect(await store.list()).toStrictEqual([])
			expect(await store.has('beta')).toBe(false)
		} finally {
			await store.clear()
		}
	})

	it.for(['', '.hidden', '..', '../escape', 'dir/file', 'dir\\file', 'bad\0id', 'with space'])(
		'refuses invalid checkpoint identifier %o with ARGUMENT',
		async (id) => {
			const store = createIndexedDBCheckpointStore({
				name: `train-idb-id-${crypto.randomUUID()}`,
			})
			try {
				const results = await Promise.all([
					captureProduction(() => store.save({ id, bytes: Uint8Array.of(1, 2) })),
					captureProduction(() => store.load(id)),
					captureProduction(() => store.has(id)),
					captureProduction(() => store.remove(id)),
				])
				expect(results.map(extractCode)).toStrictEqual([
					'ARGUMENT',
					'ARGUMENT',
					'ARGUMENT',
					'ARGUMENT',
				])
			} finally {
				await store.clear()
			}
		},
	)

	it('refuses aborted operations with ABORT and invalid entry payloads with ARGUMENT', async () => {
		const store = createIndexedDBCheckpointStore({
			name: `train-idb-abort-${crypto.randomUUID()}`,
		})
		try {
			const controller = new AbortController()
			controller.abort('stop')
			const outcomes = await Promise.all([
				captureProduction(() =>
					store.save({ id: 'step-1', bytes: Uint8Array.of(1) }, controller.signal),
				),
				captureProduction(() => store.load('step-1', controller.signal)),
				captureProduction(() => store.has('step-1', controller.signal)),
				captureProduction(() => store.list(controller.signal)),
				captureProduction(() => store.remove('step-1', controller.signal)),
				captureProduction(() => store.clear(controller.signal)),
			])
			expect(outcomes.map(extractCode)).toStrictEqual([
				'ABORT',
				'ABORT',
				'ABORT',
				'ABORT',
				'ABORT',
				'ABORT',
			])
			expect(
				extractCode(
					await captureProduction(async () =>
						Reflect.apply(store.save, store, [{ id: 'step-1', bytes: 'not-bytes' }]),
					),
				),
			).toBe('ARGUMENT')
		} finally {
			await store.clear()
		}
	})

	it('rolls back an in-flight save when its signal aborts before commit', async () => {
		const name = `train-idb-rollback-${crypto.randomUUID()}`
		const store = createIndexedDBCheckpointStore({ name })
		await store.has('warmup')
		const holder = createIndexedDBDatabase({
			name,
			stores: { checkpoints: { path: 'id' } },
		})
		const release = new AbortController()
		const held = holder.write('checkpoints', async (transaction) => {
			const target = transaction.store('checkpoints')
			while (!release.signal.aborted) {
				await target.get('warmup')
			}
		})
		try {
			await waitForDelay(20)
			const controller = new AbortController()
			const pending = captureProduction(() =>
				store.save({ id: 'aborted-mid-flight', bytes: Uint8Array.of(7, 8) }, controller.signal),
			)
			await waitForDelay(20)
			controller.abort('stop')
			const settled = await Promise.race([
				pending.then(() => 'aborted'),
				waitForDelay(500).then(() => 'blocked'),
			])
			release.abort()
			await held
			expect(settled).toBe('aborted')
			expect(extractCode(await pending)).toBe('ABORT')
			expect(await store.has('aborted-mid-flight')).toBe(false)
		} finally {
			release.abort()
			await held.catch(() => {})
			holder.close()
			await store.clear()
		}
	})

	// The pointer record alone holds `slot`, and a slot record alone holds `bytes`.
	it.for(['bytes', 'slot'] as const)(
		'keeps the committed checkpoint byte-intact when the write holding %s exceeds the quota',
		async (field) => {
			const store = createIndexedDBCheckpointStore({
				name: `train-idb-quota-${crypto.randomUUID()}`,
			})
			const descriptor = requireValue(
				Object.getOwnPropertyDescriptor(IDBObjectStore.prototype, 'put'),
			)
			try {
				await store.save({ id: 'step', bytes: Uint8Array.of(1, 2, 3) })
				Reflect.defineProperty(IDBObjectStore.prototype, 'put', {
					...descriptor,
					value(this: IDBObjectStore, ...args: readonly unknown[]): unknown {
						const [record] = args
						if (isRecord(record) && Object.hasOwn(record, field)) {
							throw new DOMException('The quota has been exceeded.', 'QuotaExceededError')
						}
						return Reflect.apply(descriptor.value, this, args)
					},
				})
				const refused = [
					await captureProduction(() => store.save({ id: 'step', bytes: Uint8Array.of(4) })),
					await captureProduction(() => store.save({ id: 'step', bytes: Uint8Array.of(5) })),
					await captureProduction(() => store.save({ id: 'fresh', bytes: Uint8Array.of(6) })),
				]
				Reflect.defineProperty(IDBObjectStore.prototype, 'put', descriptor)

				expect(refused.map(extractCode)).toStrictEqual(['SOURCE', 'SOURCE', 'SOURCE'])
				expect(refused[0]).toMatchObject({
					reason: { cause: { cause: { name: 'QuotaExceededError' } } },
				})
				expect((await store.load('step'))?.bytes).toStrictEqual(Uint8Array.of(1, 2, 3))
				expect(await store.has('fresh')).toBe(false)
				expect(await store.list()).toStrictEqual(['step'])

				await store.save({ id: 'step', bytes: Uint8Array.of(7, 8) })
				expect((await store.load('step'))?.bytes).toStrictEqual(Uint8Array.of(7, 8))
			} finally {
				Reflect.defineProperty(IDBObjectStore.prototype, 'put', descriptor)
				await store.clear()
			}
		},
	)

	it('alternates two slots, keeps only the committed one, and removes every record of an identifier', async () => {
		const name = `train-idb-slots-${crypto.randomUUID()}`
		const store = createIndexedDBCheckpointStore({ name })
		const raw = createIndexedDBDatabase({ name, stores: { checkpoints: { path: 'id' } } })
		try {
			const layouts: Array<readonly unknown[]> = []
			for (const value of [1, 2, 3]) {
				await store.save({ id: 'step', bytes: Uint8Array.of(value) })
				layouts.push(await raw.store('checkpoints').records())
			}
			expect(layouts).toStrictEqual([
				[
					{ id: 'step', slot: 0 },
					{ id: 'step:0', bytes: Uint8Array.of(1) },
				],
				[
					{ id: 'step', slot: 1 },
					{ id: 'step:1', bytes: Uint8Array.of(2) },
				],
				[
					{ id: 'step', slot: 0 },
					{ id: 'step:0', bytes: Uint8Array.of(3) },
				],
			])
			await store.remove('step')
			expect(await raw.store('checkpoints').records()).toStrictEqual([])
		} finally {
			raw.close()
			await store.clear()
		}
	})

	it('settles racing saves, removals, and clears on one whole checkpoint or none', async () => {
		const name = `train-idb-race-${crypto.randomUUID()}`
		const store = createIndexedDBCheckpointStore({ name })
		const rival = createIndexedDBCheckpointStore({ name })
		const older = new Uint8Array(64).fill(1)
		const newer = new Uint8Array(64).fill(2)
		try {
			await Promise.all([
				store.save({ id: 'race', bytes: older }),
				rival.save({ id: 'race', bytes: newer }),
			])
			const won = requireValue(await store.load('race')).bytes
			expect([older, newer]).toContainEqual(won)

			await Promise.all([store.save({ id: 'race', bytes: older }), rival.remove('race')])
			await Promise.all([store.save({ id: 'other', bytes: newer }), rival.clear()])
			const present = await store.list()
			const loaded = await Promise.all(present.map((id) => store.load(id)))
			expect(loaded.every((entry) => entry?.bytes.length === 64)).toBe(true)
		} finally {
			await store.clear()
		}
	})

	it('refuses a record without a committed slot with FORMAT and replaces it on the next save', async () => {
		const name = `train-idb-layout-${crypto.randomUUID()}`
		const store = createIndexedDBCheckpointStore({ name })
		const raw = createIndexedDBDatabase({ name, stores: { checkpoints: { path: 'id' } } })
		try {
			await raw.store('checkpoints').set({ id: 'step', bytes: Uint8Array.of(1) })
			const refused = await captureProduction(() => store.load('step'))
			expect(extractCode(refused)).toBe('FORMAT')
			await store.save({ id: 'step', bytes: Uint8Array.of(2) })
			expect((await store.load('step'))?.bytes).toStrictEqual(Uint8Array.of(2))
		} finally {
			raw.close()
			await store.clear()
		}
	})
})
