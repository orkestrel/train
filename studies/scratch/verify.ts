import { createTokenizer, digestBytes, InferError } from '@orkestrel/infer'
import { buildInitialGGUF } from '@orkestrel/train'
import { existsSync, mkdirSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import {
	SCRATCH_GRADIENT_EPSILON,
	SCRATCH_GRADIENT_SAMPLES,
	SCRATCH_VOCABULARY,
} from './constants.ts'
import { checkScratchGradients, runScratchCanary } from './gates.ts'
import {
	buildScratchArchitecture,
	buildScratchProbeMetadata,
	buildScratchRandomTokens,
	readScratchRungSpec,
} from './helpers.ts'

const DEFAULT_GRADIENT_TOKEN_COUNT = 16
const DEFAULT_CANARY_STEPS = 96

function readScratchVerifyFlag(args: readonly string[], flag: string): string | undefined {
	const index = args.indexOf(flag)
	return index >= 0 ? args[index + 1] : undefined
}

function parseScratchVerifyRung(raw: string | undefined): 1 | 2 {
	if (raw === undefined || raw === '1') return 1
	if (raw === '2') return 2
	throw new InferError(`Invalid --rung value ${JSON.stringify(raw)}; pass --rung 1 or --rung 2.`, {
		code: 'ARGUMENT',
	})
}

function parseScratchVerifyInteger(
	raw: string | undefined,
	fallback: number,
	flag: string,
	minimum: number,
): number {
	if (raw === undefined) return fallback
	const parsed = Number(raw)
	if (!Number.isSafeInteger(parsed) || parsed < minimum) {
		throw new InferError(
			`Invalid ${flag} value ${JSON.stringify(raw)}; expected integer >= ${minimum}.`,
			{ code: 'ARGUMENT', context: { flag, raw, minimum } },
		)
	}
	return parsed
}

function parseScratchVerifyPositiveNumber(
	raw: string | undefined,
	fallback: number,
	flag: string,
): number {
	if (raw === undefined) return fallback
	const parsed = Number(raw)
	if (!Number.isFinite(parsed) || parsed <= 0) {
		throw new InferError(
			`Invalid ${flag} value ${JSON.stringify(raw)}; expected finite number > 0.`,
			{ code: 'ARGUMENT', context: { flag, raw } },
		)
	}
	return parsed
}

async function runScratchVerifyGradient(args: readonly string[]): Promise<unknown> {
	const rung = parseScratchVerifyRung(readScratchVerifyFlag(args, '--rung'))
	const seed = parseScratchVerifyInteger(readScratchVerifyFlag(args, '--seed'), 1, '--seed', 0)
	const samples = parseScratchVerifyInteger(
		readScratchVerifyFlag(args, '--samples'),
		SCRATCH_GRADIENT_SAMPLES,
		'--samples',
		1,
	)
	const tokenCount = parseScratchVerifyInteger(
		readScratchVerifyFlag(args, '--tokens'),
		DEFAULT_GRADIENT_TOKEN_COUNT,
		'--tokens',
		2,
	)
	const epsilon = parseScratchVerifyPositiveNumber(
		readScratchVerifyFlag(args, '--epsilon'),
		SCRATCH_GRADIENT_EPSILON,
		'--epsilon',
	)
	const spec = readScratchRungSpec(rung)
	const architecture = buildScratchArchitecture(spec)
	const metadata = buildScratchProbeMetadata(SCRATCH_VOCABULARY)
	const baseBytes = buildInitialGGUF({
		architecture,
		context: spec.context,
		metadata,
		seed,
	})
	const base = await digestBytes(baseBytes)
	const tokens = [
		SCRATCH_VOCABULARY - 2,
		...buildScratchRandomTokens(tokenCount - 1, SCRATCH_VOCABULARY, seed + 100),
	]
	return checkScratchGradients({
		baseBytes,
		base,
		tokens,
		epsilon,
		samples,
		seed,
	})
}

async function runScratchVerifyCanary(args: readonly string[]): Promise<unknown> {
	const rung = parseScratchVerifyRung(readScratchVerifyFlag(args, '--rung'))
	const seed = parseScratchVerifyInteger(readScratchVerifyFlag(args, '--seed'), 1, '--seed', 0)
	const steps = parseScratchVerifyInteger(
		readScratchVerifyFlag(args, '--steps'),
		DEFAULT_CANARY_STEPS,
		'--steps',
		1,
	)
	const spec = readScratchRungSpec(rung)
	const tokenizer = createTokenizer(buildScratchProbeMetadata(SCRATCH_VOCABULARY))
	return runScratchCanary({
		rung: spec,
		tokenizer,
		seed,
		steps,
		backend: 'wasm',
	})
}

/**
 * Executes the `studies/scratch/verify.ts` Stage 0 CLI entrypoint (`--mode gradient | canary`).
 *
 * @param args - Command-line arguments following the script path
 */
export async function executeScratchVerifyCommand(args: readonly string[]): Promise<void> {
	const mode = readScratchVerifyFlag(args, '--mode')
	if (mode !== 'gradient' && mode !== 'canary') {
		throw new InferError(
			`Missing or invalid --mode ${JSON.stringify(mode)}; pass --mode gradient or --mode canary.`,
			{ code: 'ARGUMENT' },
		)
	}
	const payload =
		mode === 'gradient' ? await runScratchVerifyGradient(args) : await runScratchVerifyCanary(args)
	const json = JSON.stringify(payload, null, 2)
	const outPath = readScratchVerifyFlag(args, '--out')
	if (outPath !== undefined) {
		const resolvedOut = resolve(outPath)
		mkdirSync(dirname(resolvedOut), { recursive: true })
		writeFileSync(resolvedOut, `${json}\n`, 'utf8')
	}
	console.log(json)
}

if (
	process.argv[1] !== undefined &&
	existsSync(process.argv[1]) &&
	resolve(process.argv[1]) === fileURLToPath(import.meta.url)
) {
	await executeScratchVerifyCommand(process.argv.slice(2))
}
