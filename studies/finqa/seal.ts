import { isArray } from '@orkestrel/contract'
import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { runFinQAAbsorbPhase, runFinQAFitEvalPhase, runFinQASealPhase } from './helpers.ts'

/** Runs `--phase absorb`, `--phase seal`, or `--phase fit-eval [--arm base|clean|raw|shuffled|all]`. */
export async function executeFinQACommand(args: readonly string[]): Promise<void> {
	const phaseIndex = args.indexOf('--phase')
	const phase = phaseIndex >= 0 ? args[phaseIndex + 1] : 'seal'
	const armIndex = args.indexOf('--arm')
	const armRaw = armIndex >= 0 ? args[armIndex + 1] : 'all'
	if (
		armRaw !== 'all' &&
		armRaw !== 'base' &&
		armRaw !== 'clean' &&
		armRaw !== 'raw' &&
		armRaw !== 'shuffled'
	) {
		throw new Error(
			`Unknown FinQA arm ${JSON.stringify(armRaw)}; pass base, clean, raw, shuffled, or all.`,
		)
	}
	const studyDir = dirname(fileURLToPath(import.meta.url))
	if (phase === 'absorb') {
		await runFinQAAbsorbPhase(studyDir)
		return
	}
	if (phase === 'seal') {
		await runFinQASealPhase(studyDir)
		return
	}
	if (phase === 'fit-eval') {
		await runFinQAFitEvalPhase(studyDir, armRaw)
		return
	}
	throw new Error(`Unknown phase ${JSON.stringify(phase)}; pass --phase absorb, seal, or fit-eval.`)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url) &&
	isArray(process.argv)
) {
	await executeFinQACommand(process.argv.slice(2))
}
