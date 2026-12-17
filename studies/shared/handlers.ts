import type { CheckpointStoreInterface } from '@orkestrel/train'
import type { IncomingMessage, ServerResponse } from 'node:http'
import { attempt, isSuccess } from '@orkestrel/contract'
import { isCheckpointId } from '@orkestrel/train'
import { STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES, STUDY_HTTP_CHECKPOINT_PREFIX } from './constants.ts'
import {
	readStudyHTTPBody,
	readStudyRequestPathname,
	resolveStudyMaxBodyBytes,
	sendStudyBytesResponse,
	sendStudyJSONResponse,
	sendStudyTextResponse,
} from './helpers.ts'

/**
 * Handles `/scratch-checkpoint` and `/scratch-checkpoint/:id` HTTP persistence requests against a
 * {@link CheckpointStoreInterface}, returning `true` when the request path was claimed.
 */
export async function handleStudyHTTPCheckpointRequest(
	req: IncomingMessage,
	res: ServerResponse,
	checkpointStore: CheckpointStoreInterface | undefined,
	maxBodyBytes: number = STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES,
): Promise<boolean> {
	const limit = resolveStudyMaxBodyBytes(maxBodyBytes, STUDY_HTTP_CHECKPOINT_MAX_BODY_BYTES)
	const pathname = readStudyRequestPathname(req.url)
	const method = req.method ?? 'GET'

	if (pathname === STUDY_HTTP_CHECKPOINT_PREFIX) {
		if (checkpointStore === undefined) {
			sendStudyTextResponse(req, res, 503, 'Checkpoint store route is not mounted.')
			return true
		}
		if (method !== 'GET' && method !== 'DELETE') {
			sendStudyTextResponse(
				req,
				res,
				405,
				`Unsupported method ${method} for ${STUDY_HTTP_CHECKPOINT_PREFIX}.`,
				false,
				{ allow: 'GET, DELETE' },
			)
			return true
		}
		const abortController = new AbortController()
		res.once('close', () => {
			if (!res.writableEnded) abortController.abort()
		})
		if (method === 'GET') {
			const ids = await checkpointStore.list(abortController.signal)
			sendStudyJSONResponse(res, 200, ids)
			return true
		}
		await checkpointStore.clear(abortController.signal)
		res.statusCode = 204
		res.end()
		return true
	}

	const itemPrefix = `${STUDY_HTTP_CHECKPOINT_PREFIX}/`
	if (!pathname.startsWith(itemPrefix)) return false
	const rawSegment = pathname.slice(itemPrefix.length)
	if (rawSegment.includes('/')) {
		sendStudyTextResponse(req, res, 400, 'Checkpoint id must not contain path separators.')
		return true
	}
	const decoded = attempt(() => decodeURIComponent(rawSegment))
	if (!isSuccess(decoded) || decoded.value.includes('/') || !isCheckpointId(decoded.value)) {
		sendStudyTextResponse(req, res, 400, 'Invalid checkpoint identifier.')
		return true
	}
	const id = decoded.value
	if (checkpointStore === undefined) {
		sendStudyTextResponse(req, res, 503, 'Checkpoint store route is not mounted.')
		return true
	}
	if (method !== 'GET' && method !== 'HEAD' && method !== 'PUT' && method !== 'DELETE') {
		sendStudyTextResponse(
			req,
			res,
			405,
			`Unsupported method ${method} for ${STUDY_HTTP_CHECKPOINT_PREFIX}/:id.`,
			false,
			{ allow: 'GET, HEAD, PUT, DELETE' },
		)
		return true
	}

	const abortController = new AbortController()
	res.once('close', () => {
		if (!res.writableEnded) abortController.abort()
	})
	if (method === 'GET') {
		const entry = await checkpointStore.load(id, abortController.signal)
		if (entry === undefined) {
			sendStudyTextResponse(req, res, 404, `Checkpoint "${id}" not found.`)
			return true
		}
		sendStudyBytesResponse(res, 'application/octet-stream', entry.bytes)
		return true
	}
	if (method === 'HEAD') {
		const present = await checkpointStore.has(id, abortController.signal)
		res.statusCode = present ? 200 : 404
		res.end()
		return true
	}
	if (method === 'PUT') {
		const body = await readStudyHTTPBody(req, limit)
		if (!body.ok) {
			if (body.aborted) {
				if (!req.destroyed) req.destroy()
				return true
			}
			sendStudyTextResponse(req, res, body.status, body.message, true)
			return true
		}
		await checkpointStore.save({ id, bytes: body.bytes }, abortController.signal)
		res.statusCode = 204
		res.end()
		return true
	}
	await checkpointStore.remove(id, abortController.signal)
	res.statusCode = 204
	res.end()
	return true
}
