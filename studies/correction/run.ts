import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
	resolveControlsBaseDigest,
	runLiveCorrectionStudy,
	runPlantedCorrectionControls,
} from './helpers.ts'

/** Runs the live `executeCheckedCorrection` study under `train/studies/correction/`. */
export async function executeCorrectionCommand(args: readonly string[]): Promise<void> {
	const phaseIdx = args.indexOf('--phase')
	const phase = phaseIdx >= 0 ? args[phaseIdx + 1] : 'run'
	const studyDir = dirname(fileURLToPath(import.meta.url))
	if (phase === 'run') {
		await runLiveCorrectionStudy(studyDir)
		return
	}
	if (phase === 'controls') {
		const digest = resolveControlsBaseDigest(studyDir)
		const controls = await runPlantedCorrectionControls(digest)
		console.log(JSON.stringify({ phase: 'controls', controls }, null, 2))
		return
	}
	throw new Error(
		`Unknown correction phase ${JSON.stringify(phase)}; pass --phase run or controls.`,
	)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeCorrectionCommand(process.argv.slice(2))
}
