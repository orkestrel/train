import { createScratch } from '@orkestrel/test/server'
import { spawn } from 'node:child_process'
import { existsSync } from 'node:fs'
import { describe, expect, it } from 'vitest'
import {
	buildOllamaCreateBody,
	buildOllamaGenerateBody,
	checkIsolatedOrigin,
	computeFileSHA256,
	findEphemeralLoopbackPort,
	parseLlamaServerCompletion,
	parseOllamaGenerateResponse,
	resolveOllamaExecutable,
	stopIsolatedOllamaProcess,
} from './setupStudy.js'

describe('setupStudy', () => {
	it('resolves STUDY_OLLAMA when present and throws loudly when missing', () => {
		const scratch = createScratch()
		try {
			const fakeExe = scratch.write('ollama.exe', 'placeholder')
			expect(resolveOllamaExecutable({ STUDY_OLLAMA: fakeExe })).toBe(fakeExe)
			expect(() => resolveOllamaExecutable({})).toThrow('STUDY_OLLAMA')
			expect(() => resolveOllamaExecutable({ STUDY_OLLAMA: `${fakeExe}.missing` })).toThrow(
				'STUDY_OLLAMA',
			)
		} finally {
			scratch.destroy()
		}
	})

	it('validates isolated loopback origins, refuses port 11434, and allocates ephemeral ports', async () => {
		expect(checkIsolatedOrigin('http://127.0.0.1:18434')).toBe('http://127.0.0.1:18434')
		expect(() => checkIsolatedOrigin('http://127.0.0.1:11434')).toThrow('11434')
		expect(() => checkIsolatedOrigin('http://localhost:18434')).toThrow('127.0.0.1')
		const port = await findEphemeralLoopbackPort()
		expect(port).toBeGreaterThan(0)
		expect(port).not.toBe(11434)
	})

	it('builds Ollama create and generate wire bodies, parses replies, and hashes files streamingly', async () => {
		const digest = 'a'.repeat(64)
		expect(buildOllamaCreateBody('m:latest', digest)).toStrictEqual({
			model: 'm:latest',
			files: { 'model.gguf': `sha256:${digest}` },
			template: '{{ .Prompt }}',
			stream: false,
		})
		expect(buildOllamaGenerateBody('m:latest', 'Hello', 2)).toMatchObject({
			model: 'm:latest',
			prompt: 'Hello',
			raw: true,
			stream: false,
			keep_alive: 0,
			options: { temperature: 0, num_predict: 2 },
		})
		expect(parseOllamaGenerateResponse('{"response":" Paris","done":true}')).toBe(' Paris')
		expect(() => parseOllamaGenerateResponse('{"done":true}')).toThrow('Unexpected Ollama')
		expect(
			parseLlamaServerCompletion(
				JSON.stringify({
					content: ' Paris',
					completion_probabilities: [
						{ id: 42, top_logprobs: [{ id: 42, token: ' Paris', logprob: -0.1 }] },
					],
				}),
			),
		).toStrictEqual({
			content: ' Paris',
			topId: 42,
			topLogprobs: [{ id: 42, token: ' Paris', logprob: -0.1 }],
		})
		expect(() => parseLlamaServerCompletion('{"content":"x"}')).toThrow(
			'Missing completion_probabilities',
		)

		const scratch = createScratch()
		try {
			const filePath = scratch.write('sample.bin', 'abc')
			expect(await computeFileSHA256(filePath)).toBe(
				'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
			)
		} finally {
			scratch.destroy()
		}
	})

	it('terminates an isolated child process and removes its temporary store directory', async () => {
		const scratch = createScratch({ files: { 'marker.txt': 'ok' } })
		const child = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], {
			stdio: 'ignore',
			windowsHide: true,
		})
		await stopIsolatedOllamaProcess(child, scratch.path)
		expect(child.exitCode !== null || child.signalCode !== null).toBe(true)
		expect(existsSync(scratch.path)).toBe(false)
	})
})
