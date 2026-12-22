import type { DecontamBucket, DecontamRow } from './types.ts'
import { isArray, isRecord, isString } from '@orkestrel/contract'

/** Parses the `shardRow.text` of every chunk in a chunked cache record. */
export function parseDecontamChunks(chunks: readonly unknown[]): readonly string[] {
	return chunks.flatMap((chunk) => {
		const shard = isRecord(chunk) ? chunk['shardRow'] : undefined
		const text = isRecord(shard) ? shard['text'] : undefined
		return isString(text) ? [text] : []
	})
}

/**
 * Parses one source record into every canary row it holds.
 *
 * @remarks
 * A chunked cache record holds one row for each chunk. Any other record holds at most one row.
 *
 * @param value - The source record
 * @param bucket - The bucket the source supplies
 * @param id - The id the verdicts report
 */
export function parseDecontamRows(
	value: unknown,
	bucket: DecontamBucket,
	id: string,
): readonly DecontamRow[] {
	if (isRecord(value) && isArray(value['chunks'])) {
		return parseDecontamChunks(value['chunks']).map((text) => ({
			id,
			bucket,
			prompt: text,
			completion: '',
		}))
	}
	const row = parseDecontamRow(value, bucket, id)
	return row === undefined ? [] : [row]
}

/**
 * Parses a feed row or a cache row into a canary row.
 *
 * @remarks
 * A feed row holds `prompt` and `completion`. A cache row holds `text`, directly or in one nested
 * record. A chunked cache row joins the text of all its chunks; {@link parseDecontamRows} keeps them
 * apart.
 *
 * @param value - The source record
 * @param bucket - The bucket the source supplies
 * @param id - The id the verdict reports
 */
export function parseDecontamRow(
	value: unknown,
	bucket: DecontamBucket,
	id: string,
): DecontamRow | undefined {
	if (!isRecord(value)) return undefined
	const { prompt, completion } = value
	if (isString(prompt) && isString(completion)) return { id, bucket, prompt, completion }
	if (isArray(value['chunks'])) {
		const texts = parseDecontamChunks(value['chunks'])
		return texts.length === 0 ? undefined : { id, bucket, prompt: texts.join('\n'), completion: '' }
	}
	const text = [value, ...Object.values(value).filter(isRecord)]
		.map((record) => record['text'])
		.find(isString)
	return text === undefined ? undefined : { id, bucket, prompt: text, completion: '' }
}
