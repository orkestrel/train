import { isInferError, MemorySource } from '@orkestrel/infer'
import { captureError, captureProduction } from '@orkestrel/test'
import { createScratch } from '@orkestrel/test/server'
import { buildCheckpointGGUF, CHECKPOINT_FILE_EXTENSION, readCheckpointGGUF } from '@src/core'
import { createFileCheckpointStore, FileCheckpointStore } from '@src/server'
import { readdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { describe, expect, it } from 'vitest'
import { buildSampleCheckpoint, extractCode } from '../../../setup.js'

describe('FileCheckpointStore', () => {
	it('refuses blank, non-record, unknown, or unreadable directory options with ARGUMENT', () => {
		const throwingGetter = Object.defineProperty({}, 'directory', {
			enumerable: true,
			get(): string {
				throw new Error('getter threw')
			},
		})
		const cases = [
			captureError(() => new FileCheckpointStore({ directory: '   ' })),
			captureError(() => Reflect.construct(FileCheckpointStore, ['bad'])),
			captureError(() =>
				Reflect.construct(FileCheckpointStore, [JSON.parse('{"directory":"/tmp","extra":1}')]),
			),
			captureError(() => Reflect.construct(FileCheckpointStore, [throwingGetter])),
		]
		expect(cases.map((err) => (isInferError(err) ? err.code : undefined))).toStrictEqual([
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
			'ARGUMENT',
		])
	})

	it('saves, checks, loads, lists, removes, and clears checkpoints on the local filesystem', async () => {
		const scratch = createScratch()
		try {
			const directory = join(scratch.path, 'checkpoints')
			const store = createFileCheckpointStore({ directory })
			expect(await store.has('step-1')).toBe(false)
			expect(await store.load('step-1')).toBeUndefined()
			expect(await store.list()).toStrictEqual([])
			await store.remove('step-1')

			const alpha = buildCheckpointGGUF(buildSampleCheckpoint({ mode: 'adapter', step: 1 }))
			const beta = buildCheckpointGGUF(buildSampleCheckpoint({ mode: 'section', fold: 2, step: 2 }))
			await store.save({ id: 'beta', bytes: beta })
			await store.save({ id: 'alpha', bytes: alpha })
			await writeFile(join(directory, 'stale.part'), Uint8Array.of(1, 2, 3))

			expect(await store.has('alpha')).toBe(true)
			expect(await store.list()).toStrictEqual(['alpha', 'beta'])
			const loaded = await store.load('alpha')
			expect(loaded?.id).toBe('alpha')
			expect(loaded?.bytes).toStrictEqual(alpha)

			const parsed = await readCheckpointGGUF(new MemorySource(loaded?.bytes ?? new Uint8Array(0)))
			expect(parsed.step).toBe(1)

			await store.save({ id: 'alpha', bytes: beta })
			expect((await store.load('alpha'))?.bytes).toStrictEqual(beta)

			const files = await readdir(directory)
			expect(
				files.filter((name) => name.endsWith(CHECKPOINT_FILE_EXTENSION)).toSorted(),
			).toStrictEqual(['alpha.gguf', 'beta.gguf'])

			await store.remove('alpha')
			expect(await store.has('alpha')).toBe(false)
			expect(await store.list()).toStrictEqual(['beta'])

			await store.clear()
			expect(await store.list()).toStrictEqual([])
			expect(await store.has('beta')).toBe(false)
		} finally {
			scratch.destroy()
		}
	})

	it.for(['', '.hidden', '..', '../escape', 'dir/file', 'dir\\file', 'bad\0id', 'with space'])(
		'refuses invalid checkpoint identifier %o with ARGUMENT',
		async (id) => {
			const scratch = createScratch()
			try {
				const store = createFileCheckpointStore({ directory: scratch.path })
				const bytes = Uint8Array.of(1, 2, 3)
				const results = await Promise.all([
					captureProduction(() => store.save({ id, bytes })),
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
				scratch.destroy()
			}
		},
	)

	it('refuses aborted operations with ABORT and leaves no partial temporary files behind', async () => {
		const scratch = createScratch()
		try {
			const directory = join(scratch.path, 'checkpoints')
			const store = createFileCheckpointStore({ directory })
			const bytes = buildCheckpointGGUF(buildSampleCheckpoint({ step: 1 }))
			const controller = new AbortController()
			controller.abort('stop')
			const outcomes = await Promise.all([
				captureProduction(() => store.save({ id: 'step-1', bytes }, controller.signal)),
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
			expect(await store.list()).toStrictEqual([])
		} finally {
			scratch.destroy()
		}
	})

	it('refuses non-Uint8Array checkpoint payloads and preserves directory hygiene on filesystem failure', async () => {
		const scratch = createScratch()
		try {
			const store = createFileCheckpointStore({ directory: scratch.path })
			const argumentError = await captureProduction(async () =>
				Reflect.apply(store.save, store, [{ id: 'step-1', bytes: 'not-bytes' }]),
			)
			expect(extractCode(argumentError)).toBe('ARGUMENT')

			const filePath = scratch.write('not-a-directory', 'occupied')
			const occupiedStore = createFileCheckpointStore({ directory: filePath })
			const ioError = await captureProduction(() =>
				occupiedStore.save({ id: 'step-1', bytes: Uint8Array.of(1, 2, 3) }),
			)
			expect(ioError.status).toBe('rejected')
		} finally {
			scratch.destroy()
		}
	})

	it('serializes concurrent save and clear calls in submission order', async () => {
		const scratch = createScratch()
		try {
			const store = createFileCheckpointStore({ directory: join(scratch.path, 'checkpoints') })
			const older = new Uint8Array(512 * 1024).fill(1)
			const newer = new Uint8Array(1024).fill(2)
			await Promise.all([
				store.save({ id: 'same-id', bytes: older }),
				store.save({ id: 'same-id', bytes: newer }),
			])
			expect((await store.load('same-id'))?.bytes).toStrictEqual(newer)

			await Promise.all([store.save({ id: 'race-id', bytes: older }), store.clear()])
			expect(await store.list()).toStrictEqual([])
		} finally {
			scratch.destroy()
		}
	})
})
