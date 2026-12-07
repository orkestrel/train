import type { StudyHoldoutBundle } from './types.ts'
import { realpathSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'
import { STUDY_HOLDOUT_SEED } from './constants.ts'
import { generateStudyHoldoutBundle } from './helpers.ts'

/**
 * Writes the generated Track B holdout JSONL datasets and `seal.json` manifest into `directory`.
 *
 * @param directory - Target output directory. Default: `studies/holdout`
 * @returns Generated bundle written to disk
 */
export function writeStudyHoldoutSeal(
	directory: string = resolve(import.meta.dirname),
): StudyHoldoutBundle {
	const bundle = generateStudyHoldoutBundle(STUDY_HOLDOUT_SEED)
	for (const [name, content] of Object.entries(bundle.files)) {
		writeFileSync(join(directory, name), content, 'utf8')
	}
	writeFileSync(
		join(directory, 'seal.json'),
		`${JSON.stringify(bundle.seal, null, '\t')}\n`,
		'utf8',
	)
	return bundle
}

if (process.argv[1] !== undefined && realpathSync(process.argv[1]) === import.meta.filename) {
	writeStudyHoldoutSeal()
}
