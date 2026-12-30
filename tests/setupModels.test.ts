import { createScratch } from '@orkestrel/test/server'
import { describe, expect, it } from 'vitest'
import {
	buildModelFileAdapter,
	buildStudyLaunchOptions,
	measureMergeGGUFStream,
	OLLAMA_QWEN35_PATH,
	OLLAMA_SMOLLM2_BF16_DIR,
	OLLAMA_SMOLLM2_PATH,
	OLLAMA_SMOLLM2_Q4KM_PATH,
	resolveOllamaManifestBlob,
	resolveStudyModelPath,
} from './setupModels.js'

describe('setupModels', () => {
	it('exports pinned sibling model paths and model-file helper functions', () => {
		expect(OLLAMA_SMOLLM2_PATH).toContain('model.gguf')
		expect(OLLAMA_SMOLLM2_Q4KM_PATH).toContain('model.gguf')
		expect(OLLAMA_SMOLLM2_BF16_DIR).toContain('smollm2-135m-instruct')
		expect(OLLAMA_QWEN35_PATH).toContain('model.gguf')
		expect(typeof buildModelFileAdapter).toBe('function')
		expect(typeof measureMergeGGUFStream).toBe('function')
	})

	it('resolves study model paths from env overrides, sibling paths, or local Ollama manifests', () => {
		const scratch = createScratch()
		try {
			const overrideFile = scratch.write('override.gguf', 'gguf')
			const blobFile = scratch.write('models/blobs/sha256-deadbeef', 'blob')
			scratch.write(
				'models/manifests/registry.ollama.ai/library/demo/q8_0',
				JSON.stringify({
					layers: [{ mediaType: 'application/vnd.ollama.image.model', digest: 'sha256:deadbeef' }],
				}),
			)
			expect(
				resolveStudyModelPath(
					{
						envKey: 'STUDY_DEMO_GGUF',
						siblingPath: `${overrideFile}.missing`,
						ollama: ['demo', 'q8_0'],
					},
					{ STUDY_DEMO_GGUF: overrideFile },
				),
			).toBe(overrideFile)
			expect(
				resolveOllamaManifestBlob('demo', 'q8_0', { OLLAMA_MODELS: `${scratch.path}/models` }),
			).toBe(blobFile)
			expect(
				resolveStudyModelPath(
					{
						envKey: 'STUDY_DEMO_GGUF',
						siblingPath: `${overrideFile}.missing`,
						ollama: ['demo', 'q8_0'],
					},
					{ OLLAMA_MODELS: `${scratch.path}/models` },
				),
			).toBe(blobFile)
			expect(() =>
				resolveStudyModelPath(
					{
						envKey: 'STUDY_DEMO_GGUF',
						siblingPath: `${overrideFile}.missing`,
					},
					{ STUDY_DEMO_GGUF: `${overrideFile}.missing` },
				),
			).toThrow('STUDY_DEMO_GGUF')
			expect(() =>
				resolveStudyModelPath(
					{
						envKey: 'STUDY_DEMO_GGUF',
						siblingPath: `${overrideFile}.missing`,
						ollama: ['demo', 'missing'],
					},
					{ OLLAMA_MODELS: `${scratch.path}/models` },
				),
			).toThrow('STUDY_DEMO_GGUF')
		} finally {
			scratch.destroy()
		}
	})

	it('appends the GPU switch to the resolver arguments and keeps its other launch options', () => {
		const resolved = {
			executablePath: '/browsers/chromium/chrome',
			ignoreDefaultArgs: ['--hide-scrollbars'],
			args: ['--no-sandbox', '--disable-dev-shm-usage'],
		}
		expect(buildStudyLaunchOptions(resolved)).toStrictEqual({
			headless: true,
			executablePath: '/browsers/chromium/chrome',
			ignoreDefaultArgs: ['--hide-scrollbars'],
			args: ['--no-sandbox', '--disable-dev-shm-usage', '--force_high_performance_gpu'],
		})
		expect(resolved.args).toStrictEqual(['--no-sandbox', '--disable-dev-shm-usage'])
	})

	it('builds headless GPU launch options when the resolver returns no launch options or arguments', () => {
		expect(buildStudyLaunchOptions(undefined)).toStrictEqual({
			headless: true,
			args: ['--force_high_performance_gpu'],
		})
		expect(buildStudyLaunchOptions({ channel: 'chrome' })).toStrictEqual({
			headless: true,
			channel: 'chrome',
			args: ['--force_high_performance_gpu'],
		})
	})
})
