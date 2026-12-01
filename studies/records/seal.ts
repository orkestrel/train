import type { StudyHeadroomReport } from './types.ts'
import { createBackbone, createThreadExecutor } from '@orkestrel/learn'
import { createFileSource, createNodeThreadHost } from '@orkestrel/learn/server'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { OLLAMA_QWEN35_PATH, OLLAMA_SMOLLM2_PATH } from '../../tests/setupOllama.ts'
import {
	STUDY_RECORDS_DATE,
	STUDY_RECORDS_REWORD_SLICE_PER_DOMAIN,
	STUDY_RECORDS_SEED,
	STUDY_RECORDS_VERDICT_SLICE_PER_DOMAIN,
} from './constants.ts'
import {
	generateStudyRecordsBundle,
	measureStudyModelHeadroom,
	verifyStudySeal,
} from './helpers.ts'

/**
 * Resolves the `studies/records` directory on disk.
 *
 * @returns Absolute path to `studies/records`
 */
export function resolveStudyRecordsDirectory(): string {
	return dirname(fileURLToPath(import.meta.url))
}

/**
 * Writes all sealed JSONL datasets and `seal.json` into `directory` before any model runs.
 *
 * @param directory - Output directory. Default: `studies/records`
 * @param seed - Deterministic generation seed. Default: `STUDY_RECORDS_SEED`
 * @returns The generated bundle and seal manifest
 */
export function writeStudyRecordsSeal(
	directory: string = resolveStudyRecordsDirectory(),
	seed: number = STUDY_RECORDS_SEED,
): ReturnType<typeof generateStudyRecordsBundle> {
	mkdirSync(directory, { recursive: true })
	const bundle = generateStudyRecordsBundle(seed)
	for (const [name, content] of Object.entries(bundle.jsonlByFile)) {
		writeFileSync(join(directory, name), content, 'utf8')
	}
	writeFileSync(
		join(directory, 'seal.json'),
		`${JSON.stringify(bundle.seal, null, '\t')}\n`,
		'utf8',
	)
	return bundle
}

/**
 * Verifies the sealed JSONL files on disk against `seal.json`, measures untrained strict greedy
 * headroom on `smollm2:135m-instruct-q8_0` and `qwen3.5:0.8b`, and writes `headroom.json`.
 *
 * @param directory - Sealed records directory. Default: `studies/records`
 * @returns The recorded `StudyHeadroomReport`
 */
export async function writeStudyRecordsHeadroom(
	directory: string = resolveStudyRecordsDirectory(),
): Promise<StudyHeadroomReport> {
	const bundle = generateStudyRecordsBundle(STUDY_RECORDS_SEED)
	const diskFiles: Record<string, Uint8Array> = Object.fromEntries(
		Object.keys(bundle.seal.files).map((name) => [name, readFileSync(join(directory, name))]),
	)
	const violations = verifyStudySeal(bundle.seal, diskFiles)
	if (violations.length > 0) {
		throw new Error(`Sealed dataset verification failed:\n${violations.join('\n')}`)
	}

	const smollm2Backbone = await createBackbone(await createFileSource(OLLAMA_SMOLLM2_PATH), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: true,
		limit: 512,
	})
	const smollm2 = await measureStudyModelHeadroom(
		smollm2Backbone,
		'smollm2:135m-instruct-q8_0',
		bundle,
	).finally(() => smollm2Backbone.destroy())

	const qwen35Backbone = await createBackbone(await createFileSource(OLLAMA_QWEN35_PATH), {
		executor: createThreadExecutor(createNodeThreadHost()),
		strict: true,
		limit: 512,
	})
	const qwen35 = await measureStudyModelHeadroom(qwen35Backbone, 'qwen3.5:0.8b', bundle).finally(
		() => qwen35Backbone.destroy(),
	)

	const report: StudyHeadroomReport = {
		version: 1,
		seal: bundle.seal.digest,
		date: STUDY_RECORDS_DATE,
		strict: true,
		slice: {
			verdictPerDomain: STUDY_RECORDS_VERDICT_SLICE_PER_DOMAIN,
			rewordPerDomain: STUDY_RECORDS_REWORD_SLICE_PER_DOMAIN,
			promptsTotal: bundle.prompts.length,
		},
		models: {
			'smollm2:135m-instruct-q8_0': smollm2,
			'qwen3.5:0.8b': qwen35,
		},
	}
	writeFileSync(join(directory, 'headroom.json'), `${JSON.stringify(report, null, '\t')}\n`, 'utf8')
	return report
}

/**
 * Runs the CLI entry point for `--phase seal` or `--phase headroom`.
 *
 * @param args - Command-line arguments (`process.argv.slice(2)`)
 */
export async function executeStudyRecordsCommand(args: readonly string[]): Promise<void> {
	const phaseIndex = args.indexOf('--phase')
	const phase = phaseIndex >= 0 ? args[phaseIndex + 1] : 'seal'
	if (phase === 'seal') {
		const bundle = writeStudyRecordsSeal()
		console.log(
			JSON.stringify({
				phase: 'seal',
				digest: bundle.seal.digest,
				totalRows: bundle.seal.counts.totalRows,
				prompts: bundle.seal.counts.prompts,
				files: Object.keys(bundle.seal.files),
			}),
		)
		return
	}
	if (phase === 'headroom') {
		const report = await writeStudyRecordsHeadroom()
		console.log(
			JSON.stringify({
				phase: 'headroom',
				seal: report.seal,
				smollm2: {
					verdictAccuracy: report.models['smollm2:135m-instruct-q8_0'].verdict.accuracy,
					rewordOverlap: report.models['smollm2:135m-instruct-q8_0'].reword.meanTokenOverlap,
					promptMeanLogprob: report.models['smollm2:135m-instruct-q8_0'].prompts.meanTokenLogprob,
				},
				qwen35: {
					verdictAccuracy: report.models['qwen3.5:0.8b'].verdict.accuracy,
					rewordOverlap: report.models['qwen3.5:0.8b'].reword.meanTokenOverlap,
					promptMeanLogprob: report.models['qwen3.5:0.8b'].prompts.meanTokenLogprob,
				},
			}),
		)
		return
	}
	throw new Error(`Unknown phase ${JSON.stringify(phase)}; pass --phase seal or --phase headroom.`)
}

if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
	await executeStudyRecordsCommand(process.argv.slice(2))
}
