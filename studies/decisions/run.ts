import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
	runDecisionEvalAPhase,
	runDecisionEvalBPhase,
	runDecisionEvalCPhase,
	runDecisionRecalibrationPhase,
	runDecisionSealPhase,
} from './helpers.ts'

/** Executes `--phase seal`, `eval-a`, `eval-b`, `eval-c`, `recalibrate`, or `all` for `infer #25`. */
export async function executeDecisionsCommand(args: readonly string[]): Promise<void> {
	const phaseIdx = args.indexOf('--phase')
	const phase = phaseIdx >= 0 ? args[phaseIdx + 1] : 'seal'
	const studyDir = dirname(fileURLToPath(import.meta.url))
	if (phase === 'seal') {
		await runDecisionSealPhase(studyDir)
		return
	}
	if (phase === 'eval-a') {
		await runDecisionEvalAPhase(studyDir)
		return
	}
	if (phase === 'eval-b') {
		await runDecisionEvalBPhase(studyDir)
		return
	}
	if (phase === 'eval-c') {
		await runDecisionEvalCPhase(studyDir)
		return
	}
	if (phase === 'recalibrate') {
		await runDecisionRecalibrationPhase(studyDir)
		return
	}
	if (phase === 'all') {
		await runDecisionSealPhase(studyDir)
		await runDecisionEvalAPhase(studyDir)
		await runDecisionEvalBPhase(studyDir)
		await runDecisionEvalCPhase(studyDir)
		await runDecisionRecalibrationPhase(studyDir)
		return
	}
	throw new Error(
		`Unknown decisions phase ${JSON.stringify(phase)}; pass --phase seal, eval-a, eval-b, eval-c, recalibrate, or all.`,
	)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeDecisionsCommand(process.argv.slice(2))
}
