import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { runLiveRewriteStudy } from './helpers.ts'

/** Runs the live Wave 3A Stage 2 local rewrite study under `studies/rewrite/`. */
export async function executeRewriteStudyCommand(): Promise<void> {
	const studyDir = dirname(fileURLToPath(import.meta.url))
	await runLiveRewriteStudy(studyDir)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeRewriteStudyCommand()
}
