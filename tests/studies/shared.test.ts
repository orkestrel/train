import type { MatrixCase, MatrixSubject } from '@orkestrel/test'
import type { CheckpointStoreInterface } from '@orkestrel/train'
import type { IncomingMessage, ServerResponse } from 'node:http'
import type {
	StudyResumeArtifactState,
	StudyResumeCheckpointState,
	StudyResumeProgressState,
	StudyResumeState,
} from '../../studies/shared/index.ts'
import { isRecord, parseJSON } from '@orkestrel/contract'
import { UTF8_ENCODER } from '@orkestrel/infer'
import {
	appendMatrixConflict,
	buildMatrixDefinition,
	buildMatrixSubjects,
	captureProduction,
	collectMatrixOwed,
	createRecorder,
	dropMatrixRow,
	parseMatrix,
	replaceMatrixWhy,
	requireValue,
	scanMatrix,
	scanMatrixCases,
	scanMatrixConflicts,
	scanMatrixIdle,
	scanMatrixReason,
	scanMatrixSilent,
	scanMatrixSpoken,
	scanMatrixTransitions,
	scanMatrixUnlisted,
} from '@orkestrel/test'
import { createLoopback, createScratch } from '@orkestrel/test/server'
import { Finetuner } from '@orkestrel/train'
import { createFileCheckpointStore } from '@orkestrel/train/server'
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs'
import { readdir } from 'node:fs/promises'
import { createServer as createHttpServer } from 'node:http'
import { createConnection } from 'node:net'
import { join } from 'node:path'
import { PassThrough } from 'node:stream'
import { describe, expect, it } from 'vitest'
import { startScratchViteServer } from '../../studies/scratch/probe.ts'
import {
	appendStudyEvaluationProgress,
	createStudyHTTPCheckpointStore,
	handleStudyHTTPCheckpointRequest,
	isStudyBootstrapResult,
	isStudyCalibrationStats,
	isStudyCalibrationValue,
	isStudyCheckpointOptions,
	isStudyHeadRecordValue,
	isStudySha256,
	isStudyTrainerLabelArray,
	isStudyTrainerSelectionArray,
	isStudyWebGpuGenerateEntry,
	readStudyEvaluationProgress,
	readStudyHTTPBody,
	resolveStudyMaxBodyBytes,
	resolveStudyResumePlan,
	STUDY_GPU_BROWSER_HTML,
	STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES,
	STUDY_RESUME_ARTIFACT_STATES,
	STUDY_RESUME_CHECKPOINT_STATES,
	STUDY_RESUME_PROGRESS_STATES,
	StudyHTTPCheckpointStore,
	writeStudyFileAtomic,
} from '../../studies/shared/index.ts'
import studyCheckpointMatrixSource from '../fixtures/matrices/studyCheckpoint.md?raw'
import { buildFinetuneRows, buildTinyBase, extractCode } from '../setup.js'
import { createProvenanceReasonEngine, createThreadBackwardHandle } from '../setupServer.js'

const HTTP_MOUNTS = Object.freeze(['mounted', 'unmounted'] as const)
const HTTP_PRESENCES = Object.freeze(['absent', 'stored'] as const)
const HTTP_EVENTS = Object.freeze([
	'list',
	'clear',
	'get',
	'head',
	'putValid',
	'putOversized',
	'putMalformed',
	'delete',
	'badId',
	'badMethod',
] as const)

type HTTPMount = (typeof HTTP_MOUNTS)[number]
type HTTPPresence = (typeof HTTP_PRESENCES)[number]
type HTTPEvent = (typeof HTTP_EVENTS)[number]

const STUDY_CHECKPOINT_SPOKEN_RULES: ReadonlyArray<
	readonly [pattern: RegExp, fields: readonly string[]]
> = Object.freeze([
	[/\btraversal\b|\bmulti-segment\b|\binvalid\b.*\bidentifier\b/iu, ['event']],
	[/\bunmounted\b|\bmounted\b/iu, ['mount']],
	[/\babsent entry\b|\bstored entry\b|\babsent or stored\b/iu, ['from']],
	[/\bresume is disabled\b|\bresume is enabled\b/iu, ['resume']],
	[
		/\btruncated trailing\b|\bcorrupt interior\b|\bcomplete log\b|\bpartial\b.*\bprogress\b/iu,
		['progress'],
	],
	[/\bexported adapter\b|\badapter artifact\b/iu, ['adapter']],
	[/\btraining metadata\b|\bverification metadata\b/iu, ['metadata']],
])

function readBooleanHeader(value: string | number | boolean | undefined): boolean {
	if (typeof value === 'boolean') return value
	throw new Error(`Expected boolean matrix header value, got ${String(value)}.`)
}

function readCheckpointState(
	value: string | number | boolean | undefined,
): StudyResumeCheckpointState {
	if (value === 'absent' || value === 'partial' || value === 'final') return value
	throw new Error(`Unexpected checkpoint state ${String(value)}.`)
}

function readArtifactState(value: string | number | boolean | undefined): StudyResumeArtifactState {
	if (value === 'absent' || value === 'valid' || value === 'corrupt' || value === 'mismatched') {
		return value
	}
	throw new Error(`Unexpected artifact state ${String(value)}.`)
}

function readProgressState(value: string | number | boolean | undefined): StudyResumeProgressState {
	if (
		value === 'absent' ||
		value === 'partial' ||
		value === 'complete' ||
		value === 'truncatedTail' ||
		value === 'corruptInterior'
	) {
		return value
	}
	throw new Error(`Unexpected progress state ${String(value)}.`)
}

function isHTTPMount(value: string | number | boolean | undefined): value is HTTPMount {
	return value === 'mounted' || value === 'unmounted'
}

function isHTTPPresence(value: string | number | boolean | undefined): value is HTTPPresence {
	return value === 'absent' || value === 'stored'
}

function isHTTPEvent(value: string | number | boolean | undefined): value is HTTPEvent {
	return (
		value === 'list' ||
		value === 'clear' ||
		value === 'get' ||
		value === 'head' ||
		value === 'putValid' ||
		value === 'putOversized' ||
		value === 'putMalformed' ||
		value === 'delete' ||
		value === 'badId' ||
		value === 'badMethod'
	)
}

function sendRawTCPRequest(
	port: number,
	payload: string,
): Promise<{ status: number; raw: string }> {
	return new Promise((resolvePromise, rejectPromise) => {
		const socket = createConnection({ host: '127.0.0.1', port }, () => {
			socket.write(payload)
		})
		const chunks: Buffer[] = []
		socket.on('data', (chunk) => {
			chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk)
		})
		socket.on('end', () => {
			const raw = Buffer.concat(chunks).toString('utf8')
			const lineEnd = raw.indexOf('\r\n')
			const statusLine = lineEnd === -1 ? raw : raw.slice(0, lineEnd)
			const parts = statusLine.split(' ')
			const status = Number(parts[1] ?? '0')
			resolvePromise({ status, raw })
		})
		socket.on('error', rejectPromise)
	})
}

function abortRawTCPPutMidBody(port: number): Promise<void> {
	return new Promise((resolvePromise, rejectPromise) => {
		const socket = createConnection({ host: '127.0.0.1', port }, () => {
			socket.write(
				'PUT /scratch-checkpoint/aborted-mid-body HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 64\r\n\r\npartial-bytes',
			)
			setTimeout(() => {
				socket.destroy()
				resolvePromise()
			}, 15)
		})
		socket.on('error', (error) => {
			rejectPromise(error)
		})
	})
}

function sendChunkedOversizedPut(
	port: number,
	chunkText: string,
): Promise<{ status: number; raw: string }> {
	const hexLen = Buffer.byteLength(chunkText).toString(16)
	const reqText = [
		'PUT /scratch-checkpoint/chunked-too-big HTTP/1.1',
		'Host: 127.0.0.1',
		'Transfer-Encoding: chunked',
		'Connection: close',
		'',
		hexLen,
		chunkText,
		'0',
		'',
		'',
	].join('\r\n')
	return sendRawTCPRequest(port, reqText)
}

async function dispatchHTTPMatrixRequest(
	port: number,
	baseUrl: string,
	event: HTTPEvent,
): Promise<number> {
	if (event === 'list') return (await fetch(`${baseUrl}/scratch-checkpoint`)).status
	if (event === 'clear') {
		return (await fetch(`${baseUrl}/scratch-checkpoint`, { method: 'DELETE' })).status
	}
	if (event === 'get') return (await fetch(`${baseUrl}/scratch-checkpoint/item-a`)).status
	if (event === 'head') {
		return (await fetch(`${baseUrl}/scratch-checkpoint/item-a`, { method: 'HEAD' })).status
	}
	if (event === 'putValid') {
		return (
			await fetch(`${baseUrl}/scratch-checkpoint/item-a`, {
				method: 'PUT',
				body: UTF8_ENCODER.encode('valid-12'),
			})
		).status
	}
	if (event === 'putOversized') {
		return (
			await fetch(`${baseUrl}/scratch-checkpoint/item-a`, {
				method: 'PUT',
				body: new Uint8Array(64),
			})
		).status
	}
	if (event === 'putMalformed') {
		const malformed = await sendRawTCPRequest(
			port,
			'PUT /scratch-checkpoint/item-a HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: 9007199254740993\r\nConnection: close\r\n\r\n',
		)
		return malformed.status
	}
	if (event === 'delete') {
		return (await fetch(`${baseUrl}/scratch-checkpoint/item-a`, { method: 'DELETE' })).status
	}
	if (event === 'badId') {
		return (await fetch(`${baseUrl}/scratch-checkpoint/a/b`, { method: 'PUT', body: 'x' })).status
	}
	return (await fetch(`${baseUrl}/scratch-checkpoint/item-a`, { method: 'POST', body: 'x' })).status
}

async function runSingleHTTPRouteCase(subject: MatrixSubject): Promise<MatrixCase> {
	const rawMount = subject['mount']
	const rawFrom = subject['from']
	const rawEvent = subject['event']
	if (!isHTTPMount(rawMount) || !isHTTPPresence(rawFrom) || !isHTTPEvent(rawEvent)) {
		throw new Error('Malformed HTTP checkpoint matrix subject.')
	}
	const scratch = createScratch()
	const store = createFileCheckpointStore({ directory: join(scratch.path, 'store') })
	const mountBox: { activeStore: CheckpointStoreInterface | undefined } = {
		activeStore: rawMount === 'mounted' ? store : undefined,
	}
	const server = createHttpServer((req: IncomingMessage, res: ServerResponse) => {
		void handleStudyHTTPCheckpointRequest(req, res, mountBox.activeStore, 32)
			.then((handled) => {
				if (!handled && !res.headersSent) {
					res.statusCode = 404
					res.end('unhandled')
				}
			})
			.catch(() => {
				if (!res.writableEnded) {
					res.statusCode = 500
					res.end()
				}
			})
	})
	const loopback = await createLoopback(server)
	try {
		if (rawFrom === 'stored') {
			await store.save({ id: 'item-a', bytes: UTF8_ENCODER.encode('seed-checkpoint') })
		}
		const status = await dispatchHTTPMatrixRequest(loopback.port, loopback.url, rawEvent)
		const to: HTTPPresence = (await store.has('item-a')) ? 'stored' : 'absent'
		return {
			label: `http/${rawMount}/${rawFrom}/${rawEvent}`,
			subject,
			observed: { to, status },
		}
	} finally {
		await loopback.destroy()
		scratch.destroy()
	}
}

async function collectHTTPRouteMatrixCases(
	subjects: readonly MatrixSubject[],
	index: number = 0,
	acc: readonly MatrixCase[] = [],
): Promise<readonly MatrixCase[]> {
	const subject = subjects[index]
	if (subject === undefined) return acc
	const nextCase = await runSingleHTTPRouteCase(subject)
	return collectHTTPRouteMatrixCases(subjects, index + 1, [...acc, nextCase])
}

function watchServerResponseClosed(res: ServerResponse, timeoutMs: number): Promise<boolean> {
	return new Promise((resolvePromise) => {
		const doneBox = { settled: false }
		const timer = setTimeout(() => {
			if (doneBox.settled) return
			doneBox.settled = true
			if (!res.destroyed) res.destroy()
			resolvePromise(false)
		}, timeoutMs)
		res.once('close', () => {
			if (doneBox.settled) return
			doneBox.settled = true
			clearTimeout(timer)
			resolvePromise(!res.writableFinished)
		})
	})
}

function buildResumeMatrixCase(subject: MatrixSubject): MatrixCase {
	const state: StudyResumeState = {
		resume: readBooleanHeader(subject['resume']),
		checkpoint: readCheckpointState(subject['checkpoint']),
		adapter: readArtifactState(subject['adapter']),
		metadata: readArtifactState(subject['metadata']),
		progress: readProgressState(subject['progress']),
	}
	const plan = resolveStudyResumePlan(state)
	expect(plan.stage === 'refuse').toBe(plan.progress === 'refuse')
	expect(plan.stage === 'refuse').toBe(plan.action === 'refuse')
	return {
		label: `resume/${String(state.resume)}/${state.checkpoint}/${state.adapter}/${state.metadata}/${state.progress}`,
		subject,
		observed: {
			stage: plan.stage,
			progressMode: plan.progress,
			action: plan.action,
		},
	}
}

function replaceObservedValue(entry: MatrixCase, key: string, value: string | number): MatrixCase {
	return {
		...entry,
		observed: {
			...entry.observed,
			[key]: value,
		},
	}
}

function buildSampleGenerateEntry(id: string, suffix: string) {
	return {
		id,
		text: `{"answer":"${suffix}"}`,
		tokens: 5,
		ms: 12.5,
	}
}

function expectThrowingAndRevokedFalse(guard: (value: unknown) => boolean): void {
	const hostileGetter = {}
	Object.defineProperty(hostileGetter, 'id', {
		enumerable: true,
		get() {
			throw new Error('hostile getter')
		},
	})
	Object.defineProperty(hostileGetter, 'base', {
		enumerable: true,
		get() {
			throw new Error('hostile getter')
		},
	})
	Object.defineProperty(hostileGetter, 'temperature', {
		enumerable: true,
		get() {
			throw new Error('hostile getter')
		},
	})
	Object.defineProperty(hostileGetter, 'brier', {
		enumerable: true,
		get() {
			throw new Error('hostile getter')
		},
	})
	Object.defineProperty(hostileGetter, 'delta', {
		enumerable: true,
		get() {
			throw new Error('hostile getter')
		},
	})
	const revocable = Proxy.revocable({ id: 'x' }, {})
	revocable.revoke()
	expect(guard(hostileGetter)).toBe(false)
	expect(guard(revocable.proxy)).toBe(false)
}

function destroyOpenResponses(responses: readonly ServerResponse[]): void {
	for (const response of responses) {
		if (!response.destroyed) response.destroy()
	}
}

function resolveRouteMode(mounted: boolean): 'mounted' | 'unmounted' {
	return mounted ? 'mounted' : 'unmounted'
}

describe('Study shared persistence and resume suite', () => {
	it('verifies studyCheckpoint matrix structure, 40 live HTTP cells, 480 resume states, and @orkestrel/reason parity', async () => {
		const matrix = parseMatrix('studyCheckpoint', studyCheckpointMatrixSource)
		expect(matrix.rows).toHaveLength(30)
		expect(matrix.findings).toStrictEqual([])
		expect(scanMatrix(matrix)).toStrictEqual([])
		expect(scanMatrixConflicts(matrix.rows, 'ruled')).toStrictEqual([])
		expect(scanMatrixConflicts(matrix.rows, 'today')).toStrictEqual([])
		expect(collectMatrixOwed([matrix])).toStrictEqual([])

		expect(scanMatrixUnlisted(matrix, 'surface', ['http', 'resume'])).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'mount', HTTP_MOUNTS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'from', HTTP_PRESENCES)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'event', HTTP_EVENTS)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'resume', [true, false])).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'checkpoint', STUDY_RESUME_CHECKPOINT_STATES)).toStrictEqual(
			[],
		)
		expect(scanMatrixUnlisted(matrix, 'adapter', STUDY_RESUME_ARTIFACT_STATES)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'metadata', STUDY_RESUME_ARTIFACT_STATES)).toStrictEqual([])
		expect(scanMatrixUnlisted(matrix, 'progress', STUDY_RESUME_PROGRESS_STATES)).toStrictEqual([])

		const httpSubjects = buildMatrixSubjects({
			surface: ['http'],
			mount: HTTP_MOUNTS,
			from: HTTP_PRESENCES,
			event: HTTP_EVENTS,
		})
		const resumeSubjects = buildMatrixSubjects({
			surface: ['resume'],
			resume: [true, false],
			checkpoint: STUDY_RESUME_CHECKPOINT_STATES,
			adapter: STUDY_RESUME_ARTIFACT_STATES,
			metadata: STUDY_RESUME_ARTIFACT_STATES,
			progress: STUDY_RESUME_PROGRESS_STATES,
		})

		const httpCases = await collectHTTPRouteMatrixCases(httpSubjects)
		const resumeCases = resumeSubjects.map(buildResumeMatrixCase)
		expect(httpCases).toHaveLength(40)
		expect(resumeCases).toHaveLength(480)

		const allCases = [...httpCases, ...resumeCases]
		const allSubjects = allCases.map((entry) => entry.subject)
		expect(scanMatrixCases(matrix, allCases, 'today')).toStrictEqual([])
		expect(scanMatrixCases(matrix, allCases, 'ruled')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, httpSubjects, 'status', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, httpSubjects, 'to', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, resumeSubjects, 'stage', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, resumeSubjects, 'progressMode', 'today')).toStrictEqual([])
		expect(scanMatrixSilent(matrix, resumeSubjects, 'action', 'today')).toStrictEqual([])
		expect(scanMatrixIdle(matrix, allSubjects, 'today')).toStrictEqual([])
		expect(scanMatrixIdle(matrix, allSubjects, 'ruled')).toStrictEqual([])

		expect(
			scanMatrixTransitions(matrix, {
				states: HTTP_PRESENCES,
				events: HTTP_EVENTS,
				initial: ['absent'],
				guards: [
					{ surface: 'http', mount: 'mounted' },
					{ surface: 'http', mount: 'unmounted' },
				],
				time: 'ruled',
			}),
		).toStrictEqual([])
		expect(
			scanMatrixTransitions(matrix, {
				states: HTTP_PRESENCES,
				events: HTTP_EVENTS,
				initial: ['absent'],
				guards: [
					{ surface: 'http', mount: 'mounted' },
					{ surface: 'http', mount: 'unmounted' },
				],
				time: 'today',
			}),
		).toStrictEqual([])

		expect(scanMatrixSpoken(matrix, STUDY_CHECKPOINT_SPOKEN_RULES)).toStrictEqual([])
		const engine = createProvenanceReasonEngine()
		expect(engine.validate(buildMatrixDefinition(matrix, 'today')).valid).toBe(true)
		expect(engine.validate(buildMatrixDefinition(matrix, 'ruled')).valid).toBe(true)
		expect(scanMatrixReason(matrix, allSubjects, engine, 'today')).toStrictEqual([])
		expect(scanMatrixReason(matrix, allSubjects, engine, 'ruled')).toStrictEqual([])
	}, 60_000)

	it('catches planted negative controls across studyCheckpoint matrix scanners and reason engine', () => {
		const matrix = parseMatrix('studyCheckpoint', studyCheckpointMatrixSource)
		const resumeSubjects = buildMatrixSubjects({
			surface: ['resume'],
			resume: [true, false],
			checkpoint: STUDY_RESUME_CHECKPOINT_STATES,
			adapter: STUDY_RESUME_ARTIFACT_STATES,
			metadata: STUDY_RESUME_ARTIFACT_STATES,
			progress: STUDY_RESUME_PROGRESS_STATES,
		})
		const resumeCases = resumeSubjects.map(buildResumeMatrixCase)
		const firstCase = requireValue(resumeCases[0])
		const diverged = scanMatrixCases(
			matrix,
			[replaceObservedValue(firstCase, 'stage', 'refuse')],
			'today',
		)
		expect(diverged.some((finding) => finding.rule === 'outcome')).toBe(true)

		const withoutRow = dropMatrixRow(matrix, 'studyCheckpoint-28')
		expect(scanMatrixSilent(withoutRow, resumeSubjects, 'action', 'today').length).toBeGreaterThan(
			0,
		)

		const conflicted = appendMatrixConflict(
			matrix,
			'studyCheckpoint-18',
			'stage',
			'refuse',
			'studyCheckpoint-999',
		)
		expect(scanMatrix(conflicted).some((finding) => finding.rule === 'conflict')).toBe(true)

		const ungrounded = replaceMatrixWhy(
			matrix,
			'studyCheckpoint-18',
			'Restarts fresh training when the exported adapter and truncated trailing progress fail.',
		)
		expect(
			scanMatrixSpoken(ungrounded, STUDY_CHECKPOINT_SPOKEN_RULES).some(
				(finding) => finding.id === 'studyCheckpoint-18' && finding.rule === 'condition',
			),
		).toBe(true)

		const mutatedMatrix = parseMatrix(
			'studyCheckpoint',
			studyCheckpointMatrixSource.replace(
				/(\|\s*studyCheckpoint-18\s*\|\s*resume\s*\|\s*)false(\s*\|)/u,
				'$1maybe$2',
			),
		)
		expect(scanMatrixUnlisted(mutatedMatrix, 'resume', [true, false]).length).toBeGreaterThan(0)

		const engine = createProvenanceReasonEngine()
		const disagreeing = scanMatrixReason(matrix, resumeSubjects.slice(0, 1), {
			validate: (definition) => engine.validate(definition),
			reason: () => ({
				reasoning: 'logical',
				rules: [{ id: 'studyCheckpoint-18', state: 'met' }],
			}),
		})
		expect(disagreeing.some((finding) => finding.id === 'studyCheckpoint-18')).toBe(true)
	})

	it('enforces unmounted 503, bad-id 400 precedence, 405 allow headers, streaming 413, raw abort, and framing validation', async () => {
		const scratch = createScratch()
		const store = createFileCheckpointStore({ directory: join(scratch.path, 'store') })
		const seedBytes = UTF8_ENCODER.encode('preserve-me')
		await store.save({ id: 'keep-entry', bytes: seedBytes })

		const mountedBox: { active: boolean } = { active: true }
		const server = createHttpServer((req: IncomingMessage, res: ServerResponse) => {
			const selected = resolveRouteMode(mountedBox.active) === 'mounted' ? store : undefined
			void handleStudyHTTPCheckpointRequest(req, res, selected, 16)
				.then((handled) => {
					if (!handled && !res.headersSent) {
						res.statusCode = 404
						res.end('unhandled')
					}
				})
				.catch(() => {
					if (!res.writableEnded) {
						res.statusCode = 500
						res.end()
					}
				})
		})
		const loopback = await createLoopback(server)
		try {
			const invalidLimit = await captureProduction(() => resolveStudyMaxBodyBytes(0))
			expect(extractCode(invalidLimit)).toBe('ARGUMENT')
			expect(extractCode(await captureProduction(() => resolveStudyMaxBodyBytes(-5)))).toBe(
				'ARGUMENT',
			)
			expect(extractCode(await captureProduction(() => resolveStudyMaxBodyBytes(1.5)))).toBe(
				'ARGUMENT',
			)
			expect(extractCode(await captureProduction(() => resolveStudyMaxBodyBytes(Number.NaN)))).toBe(
				'ARGUMENT',
			)

			const badCollectionMethod = await fetch(`${loopback.url}/scratch-checkpoint`, {
				method: 'POST',
			})
			expect(badCollectionMethod.status).toBe(405)
			expect(badCollectionMethod.headers.get('allow')).toBe('GET, DELETE')

			const badItemMethod = await fetch(`${loopback.url}/scratch-checkpoint/keep-entry`, {
				method: 'PATCH',
			})
			expect(badItemMethod.status).toBe(405)
			expect(badItemMethod.headers.get('allow')).toBe('GET, HEAD, PUT, DELETE')

			mountedBox.active = false
			expect((await fetch(`${loopback.url}/scratch-checkpoint`)).status).toBe(503)
			expect((await fetch(`${loopback.url}/scratch-checkpoint/keep-entry`)).status).toBe(503)
			expect((await fetch(`${loopback.url}/scratch-checkpoint/%ZZ`)).status).toBe(400)
			expect((await fetch(`${loopback.url}/scratch-checkpoint/..%2Ffoo`)).status).toBe(400)
			expect((await fetch(`${loopback.url}/scratch-checkpoint/nul`)).status).toBe(400)
			expect((await fetch(`${loopback.url}/scratch-checkpoint/a/b`)).status).toBe(400)
			mountedBox.active = true

			const chunked413 = await sendChunkedOversizedPut(
				loopback.port,
				'this-chunk-exceeds-16-bytes-limit',
			)
			expect(chunked413.status).toBe(413)
			expect(chunked413.raw.toLowerCase()).toContain('connection: close')

			const healthyAfter413 = await fetch(`${loopback.url}/scratch-checkpoint/keep-entry`)
			expect(healthyAfter413.status).toBe(200)
			expect(new Uint8Array(await healthyAfter413.arrayBuffer())).toStrictEqual(seedBytes)

			await abortRawTCPPutMidBody(loopback.port)
			expect(await store.has('aborted-mid-body')).toBe(false)
			const intactAfterAbort = await store.load('keep-entry')
			expect(intactAfterAbort?.bytes).toStrictEqual(seedBytes)

			const duplicateLengthStream = Object.assign(new PassThrough(), {
				headers: { 'content-length': ['4', '4'] },
			})
			const duplicateRes = await Reflect.apply(readStudyHTTPBody, undefined, [
				duplicateLengthStream,
				16,
			])
			expect(duplicateRes).toStrictEqual({
				ok: false,
				status: 400,
				message: 'Invalid content-length header.',
				aborted: false,
			})

			const shortStream = Object.assign(new PassThrough(), {
				headers: { 'content-length': '10' },
			})
			const shortPromise = Reflect.apply(readStudyHTTPBody, undefined, [shortStream, 16])
			shortStream.end('abc')
			const shortRes = await shortPromise
			expect(shortRes).toStrictEqual({
				ok: false,
				status: 400,
				message: 'Request body ended after 3 bytes, expected 10.',
				aborted: false,
			})
		} finally {
			await loopback.destroy()
			scratch.destroy()
		}
	})

	it('maps StudyHTTPCheckpointStore validation, abort, transport, format, and SharedArrayBuffer copies cleanly', async () => {
		const scratch = createScratch()
		const storeDir = join(scratch.path, 'store')
		const backing = createFileCheckpointStore({ directory: storeDir })
		const modeBox: {
			mode: 'mounted' | 'unmounted' | 'badListJson' | 'badListItem' | 'hang' | 'streamError'
			abortOnHang: AbortController | undefined
			streamClosed: Promise<boolean> | undefined
			hungResponses: ServerResponse[]
		} = {
			mode: 'mounted',
			abortOnHang: undefined,
			streamClosed: undefined,
			hungResponses: [],
		}
		const server = createHttpServer((req: IncomingMessage, res: ServerResponse) => {
			if (req.url === '/scratch-checkpoint' && req.method === 'GET') {
				if (modeBox.mode === 'badListJson') {
					res.statusCode = 200
					res.setHeader('content-type', 'application/json')
					res.end('{not-json')
					return
				}
				if (modeBox.mode === 'badListItem') {
					res.statusCode = 200
					res.setHeader('content-type', 'application/json')
					res.end(JSON.stringify(['../traversal']))
					return
				}
				if (modeBox.mode === 'streamError') {
					modeBox.streamClosed = watchServerResponseClosed(res, 250)
					res.writeHead(503, { 'content-type': 'text/plain; charset=utf-8' })
					res.write('streaming-error-chunk')
					return
				}
			}
			if (modeBox.mode === 'hang') {
				modeBox.hungResponses.push(res)
				modeBox.abortOnHang?.abort()
				return
			}
			const active = modeBox.mode === 'unmounted' ? undefined : backing
			void handleStudyHTTPCheckpointRequest(req, res, active)
				.then((handled) => {
					if (!handled && !res.headersSent) {
						res.statusCode = 404
						res.end()
					}
				})
				.catch(() => {
					if (!res.writableEnded) {
						res.statusCode = 500
						res.end()
					}
				})
		})
		const loopback = await createLoopback(server)
		try {
			expect(() => Reflect.construct(StudyHTTPCheckpointStore, [{ origin: 42 }])).toThrow(
				/StudyHTTPCheckpointStore: origin/u,
			)
			expect(() => Reflect.construct(StudyHTTPCheckpointStore, [{ extra: true }])).toThrow(
				/StudyHTTPCheckpointStore:.*extra/u,
			)

			const client = createStudyHTTPCheckpointStore({ origin: `${loopback.url}/` })
			const badId = await captureProduction(() => client.load('../escape'))
			expect(extractCode(badId)).toBe('ARGUMENT')
			const badEntry = await captureProduction(() =>
				Reflect.apply(client.save, client, [{ id: 'valid-id', bytes: 'not-bytes' }]),
			)
			expect(extractCode(badEntry)).toBe('ARGUMENT')
			expect(extractCode(await captureProduction(() => client.remove('../bad')))).toBe('ARGUMENT')

			const sab = new SharedArrayBuffer(8)
			const sabView = new Uint8Array(sab)
			sabView.set([10, 20, 30, 40, 50, 60, 70, 80])
			await Reflect.apply(client.save, client, [{ id: 'sab-item', bytes: sabView }])
			const loadedSab = await client.load('sab-item')
			expect(loadedSab?.bytes).toStrictEqual(new Uint8Array([10, 20, 30, 40, 50, 60, 70, 80]))
			expect(await client.list()).toStrictEqual(['sab-item'])
			expect(await client.has('sab-item')).toBe(true)

			const preAborted = new AbortController()
			preAborted.abort()
			expect(extractCode(await captureProduction(() => client.list(preAborted.signal)))).toBe(
				'ABORT',
			)
			expect(
				extractCode(await captureProduction(() => client.remove('sab-item', preAborted.signal))),
			).toBe('ABORT')

			const inFlight = new AbortController()
			modeBox.mode = 'hang'
			modeBox.abortOnHang = inFlight
			expect(
				extractCode(await captureProduction(() => client.has('sab-item', inFlight.signal))),
			).toBe('ABORT')
			modeBox.mode = 'mounted'
			modeBox.abortOnHang = undefined

			await client.remove('never-existed')
			await client.remove('sab-item')
			expect(await client.has('sab-item')).toBe(false)
			expect(await client.list()).toStrictEqual([])

			modeBox.mode = 'streamError'
			expect(extractCode(await captureProduction(() => client.list()))).toBe('SOURCE')
			expect(await modeBox.streamClosed).toBe(true)

			modeBox.mode = 'unmounted'
			expect(extractCode(await captureProduction(() => client.list()))).toBe('SOURCE')
			expect(extractCode(await captureProduction(() => client.remove('sab-item')))).toBe('SOURCE')
			expect(extractCode(await captureProduction(() => client.clear()))).toBe('SOURCE')

			modeBox.mode = 'badListJson'
			expect(extractCode(await captureProduction(() => client.list()))).toBe('FORMAT')

			modeBox.mode = 'badListItem'
			expect(extractCode(await captureProduction(() => client.list()))).toBe('FORMAT')

			await loopback.destroy()
			expect(extractCode(await captureProduction(() => client.list()))).toBe('SOURCE')
		} finally {
			destroyOpenResponses(modeBox.hungResponses)
			await loopback.destroy().catch(() => undefined)
			scratch.destroy()
		}
	})

	it('resumes Finetuner adapter training bit-for-bit over shared HTTP route, handles final step, fresh restart, and BINDING refusal', async () => {
		const scratch = createScratch()
		const checkpointDir = join(scratch.path, 'checkpoints')
		const baseBytes = buildTinyBase()
		const rows = buildFinetuneRows(6)
		const altRows = rows.map((row, idx) => ({
			...row,
			completion: idx === 0 ? ' refuse' : row.completion,
		}))
		const fullHandle = await createThreadBackwardHandle(baseBytes)
		const firstHandle = await createThreadBackwardHandle(baseBytes)
		const secondHandle = await createThreadBackwardHandle(baseBytes)
		const thirdHandle = await createThreadBackwardHandle(baseBytes)
		const freshHandle = await createThreadBackwardHandle(baseBytes)
		const bindingHandle = await createThreadBackwardHandle(baseBytes)

		const vite = await startScratchViteServer({
			checkpointStore: createFileCheckpointStore({ directory: checkpointDir }),
			maxBodyBytes: STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES,
		})
		try {
			expect(STUDY_GPU_BROWSER_HTML).toContain("from '/studies/shared/factories.ts'")
			const transformedFactories = await vite.transformRequest('/studies/shared/factories.ts')
			const factoryCode = transformedFactories?.code ?? ''
			expect(factoryCode).toContain('createStudyHTTPCheckpointStore')
			expect(factoryCode).not.toContain('studies/scratch')
			expect(factoryCode).not.toContain('node:')
			expect(factoryCode).not.toContain('__ORKESTREL_SCRATCH_BRIDGE__')

			const viteOrigin = (vite.resolvedUrls?.local[0] ?? '').replace(/\/$/u, '')
			const store = createStudyHTTPCheckpointStore({ origin: viteOrigin })

			const uninterrupted = await new Finetuner({
				mode: 'adapter',
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				backward: fullHandle.backward,
				tokenizer: fullHandle.tokenizer,
				architecture: fullHandle.architecture,
				base: fullHandle.base,
				rows,
				optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
				loop: { epochs: 10, batch: 2, steps: 6, seed: 47 },
			}).execute()

			const abortAtFive = new AbortController()
			const firstRun = new Finetuner({
				mode: 'adapter',
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				backward: firstHandle.backward,
				tokenizer: firstHandle.tokenizer,
				architecture: firstHandle.architecture,
				base: firstHandle.base,
				rows,
				optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
				loop: { epochs: 10, batch: 2, steps: 6, seed: 47 },
				checkpoint: { store, id: 'http-adapter-resume', every: 2 },
			})
			firstRun.emitter.on('step', (event) => {
				if (event.step === 5) abortAtFive.abort()
			})
			const aborted = await captureProduction(() => firstRun.execute(abortAtFive.signal))
			expect(extractCode(aborted)).toBe('ABORT')

			const entriesAfterAbort = await readdir(checkpointDir)
			expect(entriesAfterAbort.filter((name) => name.endsWith('.part'))).toStrictEqual([])

			const startRecorder = createRecorder()
			const stepRecorder = createRecorder()
			const resumedRun = new Finetuner({
				mode: 'adapter',
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				backward: secondHandle.backward,
				tokenizer: secondHandle.tokenizer,
				architecture: secondHandle.architecture,
				base: secondHandle.base,
				rows,
				optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
				loop: { epochs: 10, batch: 2, steps: 6, seed: 47 },
				checkpoint: { store, id: 'http-adapter-resume', every: 2, resume: true },
			})
			resumedRun.emitter.on('start', (event) => {
				startRecorder.handler(event)
			})
			resumedRun.emitter.on('step', (event) => {
				stepRecorder.handler(event.step)
			})
			const resumed = await resumedRun.execute()
			expect(startRecorder.calls).toStrictEqual([
				[expect.objectContaining({ mode: 'adapter', resumed: true, step: 4, total: 6 })],
			])
			expect(stepRecorder.calls).toStrictEqual([[5], [6]])
			expect(resumed.step).toBe(uninterrupted.step)
			expect(resumed.rng).toBe(uninterrupted.rng)
			expect(resumed.bytes).toStrictEqual(uninterrupted.bytes)

			const finalStartRecorder = createRecorder()
			const finalStepRecorder = createRecorder()
			const finalResumeRun = new Finetuner({
				mode: 'adapter',
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				backward: thirdHandle.backward,
				tokenizer: thirdHandle.tokenizer,
				architecture: thirdHandle.architecture,
				base: thirdHandle.base,
				rows,
				optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
				loop: { epochs: 10, batch: 2, steps: 6, seed: 47 },
				checkpoint: { store, id: 'http-adapter-resume', every: 2, resume: true },
			})
			finalResumeRun.emitter.on('start', (event) => {
				finalStartRecorder.handler(event)
			})
			finalResumeRun.emitter.on('step', (event) => {
				finalStepRecorder.handler(event.step)
			})
			const finalResumed = await finalResumeRun.execute()
			expect(finalStartRecorder.calls).toStrictEqual([
				[expect.objectContaining({ mode: 'adapter', resumed: true, step: 6, total: 6 })],
			])
			expect(finalStepRecorder.calls).toStrictEqual([])
			expect(finalResumed.bytes).toStrictEqual(uninterrupted.bytes)

			const mismatchedBinding = await captureProduction(() =>
				new Finetuner({
					mode: 'adapter',
					adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
					backward: bindingHandle.backward,
					tokenizer: bindingHandle.tokenizer,
					architecture: bindingHandle.architecture,
					base: bindingHandle.base,
					rows: altRows,
					optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
					loop: { epochs: 10, batch: 2, steps: 6, seed: 47 },
					checkpoint: { store, id: 'http-adapter-resume', every: 2, resume: true },
				}).execute(),
			)
			expect(extractCode(mismatchedBinding)).toBe('BINDING')

			const freshStartRecorder = createRecorder()
			const freshStepRecorder = createRecorder()
			const freshRun = new Finetuner({
				mode: 'adapter',
				adapter: { rank: 4, alpha: 8, targets: ['attn_q', 'attn_v'] },
				backward: freshHandle.backward,
				tokenizer: freshHandle.tokenizer,
				architecture: freshHandle.architecture,
				base: freshHandle.base,
				rows,
				optimizer: { rate: 0.015, warmup: 2, schedule: 'cosine', clip: 1, decay: 0 },
				loop: { epochs: 10, batch: 2, steps: 6, seed: 47 },
				checkpoint: { store, id: 'http-adapter-resume', every: 2, resume: false },
			})
			freshRun.emitter.on('start', (event) => {
				freshStartRecorder.handler(event)
			})
			freshRun.emitter.on('step', (event) => {
				freshStepRecorder.handler(event.step)
			})
			const restarted = await freshRun.execute()
			expect(freshStartRecorder.calls).toStrictEqual([
				[expect.objectContaining({ mode: 'adapter', resumed: false, step: 0, total: 6 })],
			])
			expect(freshStepRecorder.calls).toStrictEqual([[1], [2], [3], [4], [5], [6]])
			expect(restarted.bytes).toStrictEqual(uninterrupted.bytes)
		} finally {
			await vite.close()
			await fullHandle.destroy()
			await firstHandle.destroy()
			await secondHandle.destroy()
			await thirdHandle.destroy()
			await freshHandle.destroy()
			await bindingHandle.destroy()
			scratch.destroy()
		}
	}, 60_000)

	it('persists NDJSON progress with zero row loss on torn or unterminated tails, writes files atomically, and hardens validators', async () => {
		const scratch = createScratch()
		const progressPath = join(scratch.path, 'nested', 'eval-progress.ndjson')
		const unterminatedPath = join(scratch.path, 'nested', 'unterminated.ndjson')
		const corruptInteriorPath = join(scratch.path, 'nested', 'corrupt-interior.ndjson')
		const badShapePath = join(scratch.path, 'nested', 'bad-shape.ndjson')
		const atomicPath = join(scratch.path, 'atomic', 'artifact.json')
		const collidingDir = join(scratch.path, 'atomic', 'dir-target')
		try {
			expect(readStudyEvaluationProgress(progressPath).size).toBe(0)

			appendStudyEvaluationProgress(progressPath, [
				buildSampleGenerateEntry('row-1', 'one'),
				buildSampleGenerateEntry('row-2', 'two'),
			])
			appendStudyEvaluationProgress(progressPath, [
				buildSampleGenerateEntry('row-2', 'two-updated'),
				buildSampleGenerateEntry('row-3', 'three'),
			])
			appendFileSync(progressPath, '{"id":"row-4","text":"truncated', 'utf8')

			const afterTear = readStudyEvaluationProgress(progressPath)
			expect(afterTear.size).toBe(3)
			expect(afterTear.get('row-2')).toStrictEqual(buildSampleGenerateEntry('row-2', 'two-updated'))
			expect(afterTear.has('row-4')).toBe(false)

			appendStudyEvaluationProgress(progressPath, [buildSampleGenerateEntry('row-4', 'four')])
			const healed = readStudyEvaluationProgress(progressPath)
			expect(healed.size).toBe(4)
			expect(healed.get('row-1')).toStrictEqual(buildSampleGenerateEntry('row-1', 'one'))
			expect(healed.get('row-3')).toStrictEqual(buildSampleGenerateEntry('row-3', 'three'))
			expect(healed.get('row-4')).toStrictEqual(buildSampleGenerateEntry('row-4', 'four'))

			appendFileSync(progressPath, '{"id":"row-5","text":"torn-no-append', 'utf8')
			appendStudyEvaluationProgress(progressPath, [])
			const emptyAppendHealedText = readFileSync(progressPath, 'utf8')
			expect(emptyAppendHealedText.endsWith('\n')).toBe(true)
			expect(emptyAppendHealedText).not.toContain('torn-no-append')
			expect([...readStudyEvaluationProgress(progressPath).keys()]).toStrictEqual([
				'row-1',
				'row-2',
				'row-3',
				'row-4',
			])

			mkdirSync(join(scratch.path, 'nested'), { recursive: true })
			appendFileSync(
				unterminatedPath,
				`${JSON.stringify(buildSampleGenerateEntry('row-u1', 'a'))}\n${JSON.stringify(buildSampleGenerateEntry('row-u2', 'b'))}`,
				'utf8',
			)
			appendStudyEvaluationProgress(unterminatedPath, [buildSampleGenerateEntry('row-u3', 'c')])
			const repairedUnterminated = readStudyEvaluationProgress(unterminatedPath)
			expect([...repairedUnterminated.keys()]).toStrictEqual(['row-u1', 'row-u2', 'row-u3'])

			appendFileSync(
				corruptInteriorPath,
				'{"bad-json\n{"id":"row-x","text":"ok","tokens":1,"ms":1}\n',
				'utf8',
			)
			const corruptRawBefore = readFileSync(corruptInteriorPath, 'utf8')
			expect(() => readStudyEvaluationProgress(corruptInteriorPath)).toThrow(
				/Corrupt interior record/u,
			)
			expect(() =>
				appendStudyEvaluationProgress(corruptInteriorPath, [
					buildSampleGenerateEntry('row-y', 'nope'),
				]),
			).toThrow(/Corrupt interior record/u)
			expect(readFileSync(corruptInteriorPath, 'utf8')).toBe(corruptRawBefore)

			appendFileSync(badShapePath, '{"id":"row-x","text":123}\n', 'utf8')
			expect(() => readStudyEvaluationProgress(badShapePath)).toThrow(
				/Invalid evaluation progress entry/u,
			)

			expect(() =>
				appendStudyEvaluationProgress(progressPath, [{ id: '', text: 'bad', tokens: 1, ms: 1 }]),
			).toThrow(/malformed evaluation progress entry/u)

			await writeStudyFileAtomic(atomicPath, '{"step":1}')
			await writeStudyFileAtomic(atomicPath, UTF8_ENCODER.encode('{"step":2}'))
			expect(parseJSON(readFileSync(atomicPath, 'utf8'))).toStrictEqual({ step: 2 })
			expect(
				(await readdir(join(scratch.path, 'atomic'))).filter((name) => name.endsWith('.part')),
			).toStrictEqual([])

			mkdirSync(collidingDir, { recursive: true })
			await expect(writeStudyFileAtomic(collidingDir, 'collide')).rejects.toThrow(/EPERM|EISDIR/u)
			expect(
				(await readdir(join(scratch.path, 'atomic'))).filter((name) => name.endsWith('.part')),
			).toStrictEqual([])
			expect(existsSync(collidingDir)).toBe(true)

			const validDigest = 'a'.repeat(64)
			expect(isStudySha256(validDigest)).toBe(true)
			expect(isStudySha256('A'.repeat(64))).toBe(false)
			expect(isStudyCheckpointOptions({ id: 'v6-ckpt', every: 25, resume: true })).toBe(true)
			expect(isStudyCheckpointOptions({ id: '../bad', every: 25, resume: true })).toBe(false)
			expect(isStudyWebGpuGenerateEntry(buildSampleGenerateEntry('e1', 'ok'))).toBe(true)
			expect(
				isStudyHeadRecordValue({ base: validDigest, depth: 2, labels: ['a'], metrics: {} }),
			).toBe(true)
			expect(isStudyTrainerLabelArray([{ label: 'a', rows: 1, auc: 0.9, table: [] }])).toBe(true)
			expect(isStudyTrainerSelectionArray([{ penalty: 1, auc: 0.9 }])).toBe(true)
			expect(isStudyCalibrationValue({ temperature: 1, bias: [0] })).toBe(true)
			expect(isStudyCalibrationStats({ brier: 0.1, ece: 0.05 })).toBe(true)
			expect(
				isStudyBootstrapResult({
					delta: 0.1,
					baseline: 0.7,
					candidate: 0.8,
					error: 0.02,
					probability: 0.95,
					observations: 100,
					clusters: 10,
					interval: { lower: 0.05, upper: 0.15, level: 0.95 },
					control: { delta: 0, probability: 0.5, seed: 42 },
				}),
			).toBe(true)
			expect(
				isStudyBootstrapResult({
					delta: 0.1,
					baseline: 0.7,
					candidate: 0.8,
					error: 0.02,
					probability: 0.95,
					observations: 100,
					clusters: 10,
					interval: { lower: 0.05, upper: 0.15, level: 0.95 },
					control: { delta: 0, probability: 0.5, observations: 100 },
				}),
			).toBe(false)

			for (const guard of [
				isStudySha256,
				isStudyCheckpointOptions,
				isStudyWebGpuGenerateEntry,
				isStudyHeadRecordValue,
				isStudyTrainerLabelArray,
				isStudyTrainerSelectionArray,
				isStudyCalibrationValue,
				isStudyCalibrationStats,
				isStudyBootstrapResult,
			]) {
				expectThrowingAndRevokedFalse(guard)
			}
			expect(isRecord(parseJSON('{"ok":true}'))).toBe(true)
		} finally {
			scratch.destroy()
		}
	})
})
