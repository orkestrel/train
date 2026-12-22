import { join, resolve } from 'node:path'
import { CANARY_REPORT_PATH, CANARY_ROOT } from './constants.ts'
import { executeCanary } from './helpers.ts'

// An optional first argument names another data root.
const root = resolve(process.argv[2] ?? CANARY_ROOT)
const path = join(root, CANARY_REPORT_PATH)
const report = await executeCanary(root, path)

console.log(JSON.stringify(report, null, 2))
console.log(
	`${report.passed && report.v2.passed ? 'PASS' : 'FAIL'}: ${path} (v3=${report.passed}, v2Sidecar=${report.v2.passed}, v2Direct=${report.v2.directImmutableEnvelopeMarking.passed})`,
)
if (!report.passed || !report.v2.passed) process.exitCode = 1
