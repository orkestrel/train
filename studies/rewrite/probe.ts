import { existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
	formatRewriteProbeTable,
	runRewriteVerifyProbe,
	writeRewriteProbeReport,
} from './helpers.ts'

/** Runs the Stage 1 live `Narrator.verify` probe and writes `tmp/phase6/wave3a-probe.json`. */
export function executeRewriteProbeCommand(): void {
	const studyDir = dirname(fileURLToPath(import.meta.url))
	const output = resolve(studyDir, '../../tmp/phase6/wave3a-probe.json')
	const report = runRewriteVerifyProbe(resolve(studyDir, '../records'))
	writeRewriteProbeReport(output, report)
	console.log(formatRewriteProbeTable(report).join('\n'))
	console.log(`admitted: ${report.admittedCells.join(', ') || 'none'}`)
	console.log(`written: ${output}`)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	executeRewriteProbeCommand()
}
