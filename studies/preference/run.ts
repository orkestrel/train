import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { runLivePreferenceStudy } from './helpers.ts'

/** Runs the live Wave 3B local subjective preference study under `studies/preference/`. */
export async function executePreferenceStudyCommand(): Promise<void> {
	const studyDir = dirname(fileURLToPath(import.meta.url))
	await runLivePreferenceStudy(studyDir)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executePreferenceStudyCommand()
}
