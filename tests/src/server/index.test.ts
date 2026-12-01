import * as entry from '@src/server'
import { describe, expect, it } from 'vitest'

describe('src server entry', () => {
	it('exposes the row file reader, the head file writer, and the file checkpoint store, and nothing else', () => {
		expect(Object.keys(entry).toSorted()).toStrictEqual([
			'FileCheckpointStore',
			'buildFileByteSink',
			'createFileCheckpointStore',
			'readRowFile',
			'writeHeadFile',
			'writeMergedFile',
			'writeMergedGGUFFile',
			'writeMergedSafetensorsFile',
		])
	})
})
