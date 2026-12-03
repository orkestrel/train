import type { IncomingMessage, ServerResponse } from 'node:http'
import type { Browser, Page } from 'playwright'
import { createReadStream, existsSync, readdirSync, readFileSync, statSync } from 'node:fs'
import { createServer as createHTTPServer } from 'node:http'
import { extname, join, resolve, sep } from 'node:path'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { chromium } from 'playwright'
import { resolveBrowser, resolvePinnedBrowser } from '../../configs/browsers.ts'
import { TRAIN_WORKSPACE_ROOT } from '../../tests/setupOllama.ts'
import { STUDY_MIME_TYPES } from './constants.ts'

/** Builds an import map covering `@orkestrel/train` and installed `@orkestrel/*` browser modules. */
export function buildStudyImportMap(): Readonly<Record<string, string>> {
	const baseEntries: ReadonlyArray<readonly [string, string]> = [
		['@orkestrel/train', '/dist/src/core/index.js'],
		['@orkestrel/train/browser', '/dist/src/browser/index.js'],
		['@orkestrel/train/server', '/dist/src/server/index.js'],
	]
	const scopeRoot = join(TRAIN_WORKSPACE_ROOT, 'node_modules', '@orkestrel')
	const packageEntries: ReadonlyArray<readonly [string, string]> = existsSync(scopeRoot)
		? readdirSync(scopeRoot).flatMap((name): ReadonlyArray<readonly [string, string]> => {
				if (name === 'train') return []
				const manifestPath = join(scopeRoot, name, 'package.json')
				if (!existsSync(manifestPath)) return []
				const manifest = parseJSON(readFileSync(manifestPath, 'utf8'))
				const exported = isRecord(manifest) ? manifest['exports'] : undefined
				if (!isRecord(exported)) return []
				return Object.entries(exported).flatMap(
					([subpath, entry]): ReadonlyArray<readonly [string, string]> => {
						if (!subpath.startsWith('.')) return []
						const imported = isRecord(entry) ? entry['import'] : entry
						const target = isRecord(imported) ? imported['default'] : imported
						if (typeof target !== 'string' || !target.endsWith('.js')) return []
						const specifier =
							subpath === '.' ? `@orkestrel/${name}` : `@orkestrel/${name}/${subpath.slice(2)}`
						return [[specifier, `/node_modules/@orkestrel/${name}/${target.replace(/^\.\//, '')}`]]
					},
				)
			})
		: []
	return Object.fromEntries([...baseEntries, ...packageEntries])
}

/** Streams a local GGUF model file with HTTP byte-range support. */
export function serveModelRange(
	modelPath: string,
	request: IncomingMessage,
	response: ServerResponse,
): void {
	const size = statSync(modelPath).size
	const range = request.headers.range
	const match = range === undefined ? null : /^bytes=(\d+)-(\d*)$/.exec(range)
	if (match === null) {
		response.writeHead(200, {
			'content-type': 'application/octet-stream',
			'content-length': size,
			'accept-ranges': 'bytes',
		})
		if (request.method === 'HEAD') response.end()
		else createReadStream(modelPath).pipe(response)
		return
	}
	const start = Number(match[1])
	const end =
		match[2] === '' || match[2] === undefined ? size - 1 : Math.min(Number(match[2]), size - 1)
	response.writeHead(206, {
		'content-type': 'application/octet-stream',
		'content-length': end - start + 1,
		'content-range': `bytes ${start}-${end}/${size}`,
		'accept-ranges': 'bytes',
	})
	if (request.method === 'HEAD') response.end()
	else createReadStream(modelPath, { start, end }).pipe(response)
}

/** Serves the minimal import-map HTML document, the model GGUF, and built workspace ES modules. */
export function serveRehearseRequest(
	modelPath: string,
	pageHTML: string,
	request: IncomingMessage,
	response: ServerResponse,
): void {
	const requestPath = decodeURIComponent((request.url ?? '/').split('?')[0] ?? '/')
	if (requestPath === '/' || requestPath === '/index.html') {
		response.writeHead(200, { 'content-type': 'text/html; charset=utf-8' })
		response.end(pageHTML)
		return
	}
	if (requestPath === '/smollm2.gguf') {
		serveModelRange(modelPath, request, response)
		return
	}
	const file = resolve(TRAIN_WORKSPACE_ROOT, `.${requestPath}`)
	const allowed = [
		resolve(TRAIN_WORKSPACE_ROOT, 'dist'),
		resolve(TRAIN_WORKSPACE_ROOT, 'node_modules'),
	].some((root) => file.startsWith(root + sep))
	if (!allowed || !existsSync(file) || !statSync(file).isFile()) {
		response.statusCode = 404
		response.end('not found')
		return
	}
	response.writeHead(200, {
		'content-type': STUDY_MIME_TYPES[extname(file)] ?? 'application/octet-stream',
	})
	createReadStream(file).pipe(response)
}

/** Launches a headless WebGPU Chromium page backed by a local HTTP module and model server. */
export async function executeWebGPUPage<T>(
	modelPath: string,
	callback: (page: Page, modelURL: string) => Promise<T>,
): Promise<T> {
	const importMap = JSON.stringify({ imports: buildStudyImportMap() })
	const pageHTML = `<!doctype html><html><head><script type="importmap">${importMap}</script></head><body></body></html>`
	const server = createHTTPServer((request, response) =>
		serveRehearseRequest(modelPath, pageHTML, request, response),
	)
	await new Promise<void>((ready, fail) => {
		server.once('error', fail)
		server.listen(0, '127.0.0.1', () => ready())
	})
	try {
		const address = server.address()
		if (address === null || typeof address === 'string') {
			throw new Error('Failed to bind local WebGPU rehearsal server.')
		}
		const origin = `http://127.0.0.1:${address.port}`
		const modelURL = `${origin}/smollm2.gguf`
		const launchConfig = resolveBrowser(resolvePinnedBrowser(), process.platform, process.env)
		const existingArguments = launchConfig.launchOptions?.args ?? []
		const browser: Browser = await chromium.launch({
			headless: true,
			...(launchConfig.launchOptions ?? {}),
			args: [
				...existingArguments,
				'--force_high_performance_gpu',
				'--enable-unsafe-webgpu',
				'--enable-features=WebGPU',
			],
		})
		try {
			const page: Page = await browser.newPage()
			await page.goto(`${origin}/`, { waitUntil: 'load' })
			return await callback(page, modelURL)
		} finally {
			await browser.close()
		}
	} finally {
		server.close()
	}
}
