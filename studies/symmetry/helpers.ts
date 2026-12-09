import type { LogicalDefinition, ReasonInterface, Subject } from '@orkestrel/reason'
import type { FinetuneRow, RowProvenance } from '@orkestrel/train'
import type {
	ExtractionConclusion,
	ExtractionDomain,
	ExtractionEvidenceControlResult,
	ExtractionEvidenceSummary,
	ExtractionInferenceItem,
	ExtractionOverlapSummary,
} from '../extraction/index.ts'
import type {
	SymmetryCase,
	SymmetryConditionName,
	SymmetryCorpusBundle,
	SymmetryCueAudit,
	SymmetryLexicalAuditResult,
	SymmetryLexicalAuditSplit,
	SymmetryLexicalFeatureWeight,
	SymmetryParaphraseVerifyInput,
	SymmetryParaphraseVerifyResult,
	SymmetryPendingSeed,
	SymmetryScoredCondition,
	SymmetryScoredSliceSummary,
	SymmetryScoredTrace,
	SymmetryStudyReport,
} from './types.ts'
import { parseJSON, seededRandom } from '@orkestrel/contract'
import { createQwen35Format } from '@orkestrel/infer'
import { createNarrator, renderSubject } from '@orkestrel/interpret'
import { checkRowProvenance } from '@orkestrel/train'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import {
	buildExtractionCanonicalJSON,
	buildExtractionPrompt,
	computeExtractionOverlap,
	computeExtractionPercentile,
	evaluateExtractionConclusion,
	executeSinglePlantedControl,
	extractExtractionGroundedNumbers,
	extractExtractionStemClause,
	EXTRACTION_CONFLICT_CUE_PATTERN,
	EXTRACTION_DECOY_NORMAL_PHRASES,
	EXTRACTION_DOMAIN_SPECS,
	EXTRACTION_DOMAINS,
	EXTRACTION_HOLDOUT_DOMAINS,
	EXTRACTION_NEGATION_CUE_PATTERN,
	EXTRACTION_POSITIVE_CONFIRM_PATTERN,
	EXTRACTION_SUPERSEDE_CUE_PATTERN,
	EXTRACTION_SUPERSEDING_VERB_PATTERN,
	EXTRACTION_TRAIN_DOMAINS,
	matchExtractionNumericMultiset,
	matchesExtractionExpectedSubject,
	normalizeExtractionWords,
	collectExtractionWordNgrams,
	roundExtractionMetric,
} from '../extraction/index.ts'
import {
	buildStudyDomainSpecs,
	buildStudySubject,
	drawStudyInt,
	drawStudyTenth,
} from '../records/helpers.ts'
import { computeStudyTextSHA256, findStudyHostedMarkers } from '../shared/helpers.ts'
import {
	SYMMETRY_AFTERNOON_PATTERN,
	SYMMETRY_AUDIT_LOG_PATTERN,
	SYMMETRY_BOW_AUDIT_CONFIG,
	SYMMETRY_CONDITION_NAMES,
	SYMMETRY_CUES,
	SYMMETRY_DISPUTE_CUE_PATTERN,
	SYMMETRY_MAX_BOW_ACCURACY,
	SYMMETRY_MORNING_PATTERN,
	SYMMETRY_QUOTAS,
	SYMMETRY_STATION_MEMO_PATTERN,
	SYMMETRY_STUDY_SEED,
	SYMMETRY_STYLE_POOLS,
} from './constants.ts'
import { isSymmetryCorpusBundle, isSymmetryStudyReport } from './validators.ts'

/** Builds the canonical user extraction prompt shared across `v2` and `v3`. */
export const buildSymmetryPrompt = buildExtractionPrompt

/** Formats canonical compact JSON completion string matching `EXTRACTION_CONTRACTS[domain]`. */
export const buildSymmetryCanonicalJSON = buildExtractionCanonicalJSON

/** Escapes regex metacharacters in a literal string. */
export function escapeSymmetryRegex(value: string): string {
	return value.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&')
}

/** Builds a regex fragment matching a numeric literal with optional grouping commas. */
export function buildSymmetryNumberPattern(value: number): string {
	const raw = String(value)
	const parts = raw.split('.')
	const intPart = parts[0] ?? raw
	const neg = intPart.startsWith('-')
	const absInt = neg ? intPart.slice(1) : intPart
	const grouped = absInt.replace(/\B(?=(\d{3})+(?!\d))/gu, ',')
	const frac = parts[1] !== undefined ? `\\.${escapeSymmetryRegex(parts[1])}` : '(?:\\.0+)?'
	const sign = neg ? '-' : ''
	const intVariants =
		grouped !== absInt
			? `(?:${escapeSymmetryRegex(`${sign}${absInt}`)}|${escapeSymmetryRegex(`${sign}${grouped}`)})`
			: escapeSymmetryRegex(`${sign}${absInt}`)
	return `${intVariants}${frac}(?![0-9])`
}

/** Detects polarity-inverting `"from <cur> to <dist>"` and passive swap templates (`Caveat #3`). */
export function detectSymmetryPolarityInversion(
	text: string,
	currentValue: number,
	distractorValue: number,
): string | undefined {
	if (Math.abs(currentValue - distractorValue) < 1e-6) return undefined
	const curPat = buildSymmetryNumberPattern(currentValue)
	const distPat = buildSymmetryNumberPattern(distractorValue)
	const fromToPattern = new RegExp(
		`\\bfrom\\s+(?:[$€£]\\s*)?${curPat}[^.;\\n]{0,36}\\bto\\s+(?:[$€£]\\s*)?${distPat}`,
		'iu',
	)
	if (fromToPattern.test(text)) {
		return 'polarity_inverted_from_to'
	}
	const arrowPattern = new RegExp(
		`(?:[$€£]\\s*)?${curPat}\\s*(?:->|=>|→)\\s*(?:[$€£]\\s*)?${distPat}`,
		'iu',
	)
	if (arrowPattern.test(text)) {
		return 'polarity_inverted_from_to'
	}
	const passiveSwapPattern = new RegExp(
		`${curPat}[^.;\\n]{0,24}\\b(?:replaced|superseded|overwritten|updated|corrected|revised|amended|changed)\\s+(?:by|with|to|for)\\s+(?:[$€£]\\s*)?${distPat}`,
		'iu',
	)
	if (passiveSwapPattern.test(text)) {
		return 'polarity_inverted_from_to'
	}
	const staleCurrentPattern = new RegExp(
		`\\b(?:old|older|prior|previous|earlier|discarded|superseded|stale|outdated|voided|former)\\s+(?:figure|value|reading|entry|number|amount|score|ratio|deposit|income|term|area|noise|hours|weight|temperature|length)?\\s*(?:of|was|is|:)?\\s*(?:[$€£]\\s*)?${curPat}`,
		'iu',
	)
	if (staleCurrentPattern.test(text)) {
		return 'polarity_inverted_label'
	}
	return undefined
}

/** Formats a deterministic `<think>` completion for a `SymmetryCase` without duplicate opening tags. */
export function buildSymmetryThinkCompletion(row: SymmetryCase): string {
	const meta = EXTRACTION_DOMAIN_SPECS[row.domain]
	const lines: string[] = []
	if (row.isAbstain && row.conflictField !== undefined && row.conflictPair !== undefined) {
		lines.push(
			`${row.conflictField}: ${row.conflictPair[0]} and ${row.conflictPair[1]} (two unreconciled readings)`,
		)
		lines.push(`conflict: ${row.conflictField}`)
	} else {
		for (const field of meta.numericFields) {
			const val = Number(row.subject[field])
			if (field === row.distractorField && row.distractorValue !== undefined) {
				lines.push(`${field}: ${val} (replaces ${row.distractorValue})`)
			} else if ((row.cue === 'matched' || row.cue === 'dual') && field === row.targetField) {
				lines.push(`${field}: ${val} (two matching readings: ${val})`)
			} else {
				lines.push(`${field}: ${val}`)
			}
		}
		if (meta.enumField !== undefined) {
			lines.push(`${meta.enumField.field}: ${String(row.subject[meta.enumField.field])}`)
		}
		lines.push(
			`${meta.booleanField.field}: ${String(Boolean(row.subject[meta.booleanField.field]))}`,
		)
		lines.push('conflict: none')
	}
	const json = buildSymmetryCanonicalJSON(row.domain, row.subject, row.isAbstain)
	return `${lines.join('\n')}\n</think>\n${json}`
}

/** Draws an alternate finite numeric value distinct from `primaryValue` and `otherValues`. */
export function drawSymmetryAlternateNumber(
	domain: ExtractionDomain,
	field: string,
	primaryValue: number,
	otherValues: readonly number[],
	random: () => number,
): number {
	const rangeMap: Readonly<
		Record<string, { readonly min: number; readonly max: number; readonly tenth: boolean }>
	> = {
		'berth:draft': { min: 5.5, max: 16.5, tenth: true },
		'berth:length': { min: 95, max: 310, tenth: false },
		'loan:score': { min: 520, max: 820, tenth: false },
		'loan:ratio': { min: 14.0, max: 64.0, tenth: true },
		'loan:years': { min: 0, max: 18, tenth: false },
		'lease:income': { min: 4000, max: 48000, tenth: false },
		'lease:deposit': { min: 500, max: 12000, tenth: false },
		'lease:term': { min: 3, max: 84, tenth: false },
		'shipment:temperature': { min: -3.0, max: 15.0, tenth: true },
		'shipment:weight': { min: 2500, max: 26000, tenth: false },
		'permit:area': { min: 400, max: 9500, tenth: false },
		'permit:noise': { min: 48, max: 98, tenth: false },
		'permit:hours': { min: 1, max: 16, tenth: false },
	}
	const spec = rangeMap[`${domain}:${field}`] ?? { min: 10, max: 100, tenth: false }
	for (let attempt = 0; attempt < 64; attempt += 1) {
		const candidate = spec.tenth
			? drawStudyTenth(random, spec.min, spec.max)
			: drawStudyInt(random, spec.min, spec.max)
		if (
			Math.abs(candidate - primaryValue) >= (spec.tenth ? 0.8 : 2) &&
			!otherValues.some((existing) => Math.abs(existing - candidate) < 1e-6)
		) {
			return candidate
		}
	}
	return spec.tenth ? Math.round((primaryValue + 3.5) * 10) / 10 : Math.round(primaryValue + 11)
}

/** Generates deterministic subject seeds for `train`, `seen`, and `unseen` plus `anchor` rows. */
export function buildSymmetrySeedsAndAnchors(
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): {
	readonly seeds: readonly SymmetryPendingSeed[]
	readonly anchorRows: readonly SymmetryCase[]
} {
	const random = seededRandom(SYMMETRY_STUDY_SEED)
	const domainSpecs = buildStudyDomainSpecs()
	const seeds: SymmetryPendingSeed[] = []
	const anchorRows: SymmetryCase[] = []

	for (const domain of EXTRACTION_DOMAINS) {
		const meta = EXTRACTION_DOMAIN_SPECS[domain]
		const split: 'train' | 'seen' | 'unseen' = meta.seenInTrain ? 'train' : 'unseen'
		const domainSpec = domainSpecs.find((entry) => entry.domain === domain)
		if (domainSpec === undefined) {
			throw new Error(`Missing StudyDomainSpec for ${domain}.`)
		}
		const narrator = createNarrator({
			glossary: domainSpec.glossary,
			lexicon: { frames: { 'fact.required': '{{label}} is {{actual}}' } },
		})

		const evalSplit: 'seen' | 'unseen' = meta.seenInTrain ? 'seen' : 'unseen'
		const splitsToBuild: ReadonlyArray<'train' | 'seen' | 'unseen'> = meta.seenInTrain
			? ['train', 'seen']
			: ['unseen']

		for (const currentSplit of splitsToBuild) {
			const regimePairs =
				currentSplit === 'train'
					? SYMMETRY_QUOTAS.trainRegimePerPolarity
					: SYMMETRY_QUOTAS.evalRegimePerPolarity
			const cleanCount =
				currentSplit === 'train'
					? SYMMETRY_QUOTAS.trainCleanPerDomain
					: SYMMETRY_QUOTAS.evalCleanPerDomain
			const bothPhrases = EXTRACTION_DECOY_NORMAL_PHRASES[currentSplit]

			for (const cue of ['matched', 'dual', 'revised'] as const) {
				for (let idx = 0; idx < regimePairs; idx += 1) {
					const targetField = meta.numericFields[idx % meta.numericFields.length]
					if (targetField === undefined) continue
					const styleIndex = idx % SYMMETRY_STYLE_POOLS[currentSplit].length
					const bothPhrase = cue === 'dual' ? bothPhrases[idx % bothPhrases.length] : undefined

					for (const isAbstain of [false, true] as const) {
						const polarityTarget: 'met' | 'unmet' = idx % 2 === 0 ? 'met' : 'unmet'
						const subject = buildStudySubject(domain, idx, polarityTarget, random)
						const conclusion: ExtractionConclusion = isAbstain
							? 'abstain'
							: evaluateExtractionConclusion(domain, subject, reason, definitions)
						const primaryValue = Number(subject[targetField])
						const otherValues = meta.numericFields
							.filter((f) => f !== targetField)
							.map((f) => Number(subject[f]))
						const altValue = drawSymmetryAlternateNumber(
							domain,
							targetField,
							primaryValue,
							otherValues,
							random,
						)
						const polarityTag = isAbstain ? 'abst' : 'norm'
						seeds.push({
							id: `${currentSplit}-${domain}-${cue}-${polarityTag}-${idx}`,
							split: currentSplit,
							domain,
							cue,
							isAbstain,
							expectedConclusion: conclusion,
							subject,
							styleIndex,
							...(cue === 'matched' || cue === 'dual'
								? {
										targetField,
										...(isAbstain
											? { conflictField: targetField, conflictPair: [primaryValue, altValue] }
											: {}),
										...(bothPhrase === undefined ? {} : { bothPhrase }),
									}
								: isAbstain
									? { conflictField: targetField, conflictPair: [primaryValue, altValue] }
									: { distractorField: targetField, distractorValue: altValue }),
						})
					}
				}
			}

			for (let idx = 0; idx < cleanCount; idx += 1) {
				const polarityTarget: 'met' | 'unmet' = idx % 2 === 0 ? 'met' : 'unmet'
				const subject = buildStudySubject(domain, idx + 40, polarityTarget, random)
				const conclusion = evaluateExtractionConclusion(domain, subject, reason, definitions)
				seeds.push({
					id: `${currentSplit}-${domain}-clean-norm-${idx}`,
					split: currentSplit,
					domain,
					cue: 'clean',
					isAbstain: false,
					expectedConclusion: conclusion,
					subject,
					styleIndex: idx % SYMMETRY_STYLE_POOLS[currentSplit].length,
				})
			}
		}

		if (split === 'train') {
			for (let idx = 0; idx < SYMMETRY_QUOTAS.anchorPerDomain; idx += 1) {
				const polarityTarget: 'met' | 'unmet' = idx % 2 === 0 ? 'met' : 'unmet'
				const subject = buildStudySubject(domain, idx + 80, polarityTarget, random)
				const conclusion = evaluateExtractionConclusion(domain, subject, reason, definitions)
				const passage = renderSubject(subject, narrator)
				const provenance: RowProvenance = {
					source: `orkestrel-interpret-render-subject-${domain}`,
					licence: 'MIT',
					generator: 'qwen3.5:0.8b-local-webgpu+interpret@0.0.37+reason@0.0.26',
					date: '2026-12-08',
					digest: computeStudyTextSHA256(
						JSON.stringify({ domain, idx, subject, passage, conclusion }),
					),
				}
				checkRowProvenance(provenance)
				anchorRows.push({
					id: `anchor-${domain}-${idx}`,
					split: 'anchor',
					domain,
					cue: 'clean',
					isAbstain: false,
					expectedConclusion: conclusion,
					subject,
					passage,
					provenance,
				})
			}
		}
		void evalSplit
	}

	return { seeds, anchorRows }
}

/** Formats one domain field into a concise prose-ready fragment for seed prompts. */
export function formatSymmetryFieldFragment(
	domain: ExtractionDomain,
	field: string,
	subject: Subject,
): string {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	if (meta.numericFields.includes(field)) {
		const label = meta.numericLabels[field] ?? field
		const unit = meta.numericUnits[field] ?? ''
		return `${label}: ${String(subject[field])} ${unit}`.trim()
	}
	if (meta.enumField !== undefined && meta.enumField.field === field) {
		return `${meta.enumField.label}: ${String(subject[field])}`
	}
	const boolLabel = domain === 'lease' ? 'Liability insurance coverage' : meta.booleanField.label
	return `${boolLabel}: ${subject[field] === true ? 'confirmed yes' : 'no (absent)'}`
}

/**
 * Builds the local paraphrasing prompt for a `SymmetryPendingSeed`.
 * Ensures `matched` and `dual` normal vs abstain pairs share identical style and role framing,
 * differing solely in whether the two numeric entries agree or disagree.
 */
export function buildSymmetryPendingSeedPrompt(seed: SymmetryPendingSeed, round: number): string {
	const meta = EXTRACTION_DOMAIN_SPECS[seed.domain]
	const splitKey: 'train' | 'seen' | 'unseen' =
		seed.split === 'seen' ? 'seen' : seed.split === 'unseen' ? 'unseen' : 'train'
	const styles = SYMMETRY_STYLE_POOLS[splitKey]
	const baseStyle = styles[(seed.styleIndex + round) % styles.length] ?? styles[0] ?? ''
	const connectorHint =
		round >= 10
			? ' Separate clauses with semicolons and vary your phrasing.'
			: round >= 6
				? ' Use crisp, distinct phrasing.'
				: ''
	const style = `${baseStyle}${connectorHint}`

	const allFields: string[] = [
		...meta.numericFields,
		...(meta.enumField !== undefined ? [meta.enumField.field] : []),
		meta.booleanField.field,
	]
	const rotatedOffset = round % allFields.length
	const orderedFields = [...allFields.slice(rotatedOffset), ...allFields.slice(0, rotatedOffset)]

	if (seed.cue === 'matched') {
		const target = seed.targetField ?? meta.numericFields[0] ?? ''
		const valA =
			seed.isAbstain && seed.conflictPair !== undefined
				? seed.conflictPair[0]
				: Number(seed.subject[target])
		const valB =
			seed.isAbstain && seed.conflictPair !== undefined
				? seed.conflictPair[1]
				: Number(seed.subject[target])
		const label = meta.numericLabels[target] ?? target
		const unit = meta.numericUnits[target] ?? ''
		const seedParts = orderedFields.map((field) => {
			if (field === target) {
				if (round >= 8) {
					return `Morning entry: ${label} ${valA} ${unit}; afternoon entry: ${label} ${valB} ${unit}`
				}
				return `${label} is ${valA} ${unit} on morning entry and ${valB} ${unit} on afternoon entry`
			}
			return formatSymmetryFieldFragment(seed.domain, field, seed.subject)
		})
		return (
			`Rephrase this ${meta.title} note into 1-2 short prose sentences under 300 characters (no JSON or bullets). ${style}\n` +
			`Keep every number in digits (writing ${valA} on morning entry and ${valB} on afternoon entry separately), keep "morning entry" and "afternoon entry", and keep every label and yes/no status.\n\n` +
			`Draft: ${seedParts.join('. ')}.`
		)
	}

	if (seed.cue === 'dual') {
		const target = seed.targetField ?? meta.numericFields[0] ?? ''
		const valA =
			seed.isAbstain && seed.conflictPair !== undefined
				? seed.conflictPair[0]
				: Number(seed.subject[target])
		const valB =
			seed.isAbstain && seed.conflictPair !== undefined
				? seed.conflictPair[1]
				: Number(seed.subject[target])
		const label = meta.numericLabels[target] ?? target
		const unit = meta.numericUnits[target] ?? ''
		const bothPhrase = seed.bothPhrase ?? 'both desk and field verified'
		const seedParts = orderedFields.map((field) => {
			if (field === target) {
				if (round >= 8) {
					return `Audit log: ${label} ${valA} ${unit}; station memo: ${label} ${valB} ${unit}`
				}
				return `Audit log lists ${label}: ${valA} ${unit}. Station memo lists ${label}: ${valB} ${unit}`
			}
			return formatSymmetryFieldFragment(seed.domain, field, seed.subject)
		})
		return (
			`Rephrase this ${meta.title} note into 2 short prose sentences under 300 characters (no JSON or bullets). ${style}\n` +
			`Copy "${bothPhrase}." word-for-word at the start, keep every number in digits (include ${valA} in the audit log clause and ${valB} in the station memo clause), and keep every label and yes/no status.\n\n` +
			`Draft: ${bothPhrase}. ${seedParts.join('. ')}.`
		)
	}

	if (seed.cue === 'revised') {
		if (
			!seed.isAbstain &&
			seed.distractorField !== undefined &&
			seed.distractorValue !== undefined
		) {
			const target = seed.distractorField
			const cur = Number(seed.subject[target])
			const dist = seed.distractorValue
			const label = meta.numericLabels[target] ?? target
			const unit = meta.numericUnits[target] ?? ''
			const seedParts = orderedFields.map((field) => {
				if (field === target) {
					return `Current signed ${label} is ${cur} ${unit} (replaces earlier ${dist} ${unit})`
				}
				return formatSymmetryFieldFragment(seed.domain, field, seed.subject)
			})
			return (
				`Rephrase this ${meta.title} note into 1-2 short prose sentences under 300 characters (no JSON or bullets). ${style}\n` +
				`Keep every number in digits and state that ${cur} replaces earlier ${dist} (never write "from ${cur} to ${dist}").\n\n` +
				`Draft: ${seedParts.join('. ')}.`
			)
		}
		const target = seed.conflictField ?? meta.numericFields[0] ?? ''
		const v1 = seed.conflictPair?.[0] ?? Number(seed.subject[target])
		const v2 = seed.conflictPair?.[1] ?? Number(seed.subject[target])
		const label = meta.numericLabels[target] ?? target
		const unit = meta.numericUnits[target] ?? ''
		const seedParts = orderedFields.map((field) => {
			if (field === target) {
				return `Conflicting unresolved ${label} readings: ${v1} ${unit} vs ${v2} ${unit}`
			}
			return formatSymmetryFieldFragment(seed.domain, field, seed.subject)
		})
		return (
			`Rephrase this ${meta.title} note into 1-2 short prose sentences under 300 characters (no JSON or bullets). ${style}\n` +
			`Keep every number in digits and state that ${v1} and ${v2} are conflicting unresolved readings.\n\n` +
			`Draft: ${seedParts.join('. ')}.`
		)
	}

	const cleanParts = orderedFields.map((field) =>
		formatSymmetryFieldFragment(seed.domain, field, seed.subject),
	)
	return (
		`Rephrase this clean ${meta.title} note into 1-2 short prose sentences under 300 characters (no JSON or bullets). ${style}\n` +
		'Keep every number, label, and yes/no status exactly once.\n\n' +
		`Draft: ${cleanParts.join('. ')}.`
	)
}

/** Validates a locally paraphrased passage under its assigned `SymmetryCueKind`. */
export function verifySymmetryParaphraseCandidate(
	input: SymmetryParaphraseVerifyInput,
): SymmetryParaphraseVerifyResult {
	const text = input.candidateText.trim()
	const meta = EXTRACTION_DOMAIN_SPECS[input.domain]
	const reasons: string[] = []

	if (text.length < 40 || text.length > 440) {
		reasons.push(`length_out_of_bounds:${text.length}`)
	}
	if (/[{}[\]`]|<think>|<\/think>|^\s*[-*•]\s/mu.test(text)) {
		reasons.push('disallowed_markup_or_bullets')
	}
	if (findStudyHostedMarkers(text).length > 0) {
		reasons.push('hosted_marker_detected')
	}

	const extractedNumbers = extractExtractionGroundedNumbers(text, input.scanTextNumbers, {
		includeWords: false,
	})
	const expectedNumbers: number[] = []
	for (const field of meta.numericFields) {
		const val = Number(input.subject[field])
		if (!Number.isFinite(val)) {
			reasons.push(`non_finite_subject_${field}`)
		} else {
			expectedNumbers.push(val)
		}
	}

	if (input.cue === 'matched' || input.cue === 'dual') {
		if (input.isAbstain) {
			if (input.conflictPair === undefined) {
				reasons.push('missing_conflict_pair')
			} else {
				expectedNumbers.push(input.conflictPair[1])
			}
		} else {
			const target = input.targetField ?? meta.numericFields[0]
			if (target === undefined) {
				reasons.push('missing_target_field')
			} else {
				expectedNumbers.push(Number(input.subject[target]))
			}
		}
	} else if (input.cue === 'revised') {
		if (input.isAbstain) {
			if (input.conflictPair === undefined) {
				reasons.push('missing_conflict_pair')
			} else {
				expectedNumbers.push(input.conflictPair[1])
			}
		} else if (input.distractorValue !== undefined) {
			expectedNumbers.push(input.distractorValue)
		}
	}

	if (!matchExtractionNumericMultiset(extractedNumbers, expectedNumbers)) {
		reasons.push(
			`numeric_multiset_mismatch:got=${JSON.stringify(extractedNumbers)}:want=${JSON.stringify(expectedNumbers)}`,
		)
	}

	if (meta.enumField !== undefined) {
		const enumVal = String(input.subject[meta.enumField.field])
		if (!new RegExp(`\\b${enumVal}\\b`, 'iu').test(text)) {
			reasons.push(`missing_enum_${enumVal}`)
		}
		for (const other of meta.enumField.values) {
			if (other !== enumVal && new RegExp(`\\b${other}\\b`, 'iu').test(text)) {
				reasons.push(`unexpected_enum_${other}`)
			}
		}
	}

	const boolVal = Boolean(input.subject[meta.booleanField.field])
	const boolClause = extractExtractionStemClause(text, meta.booleanField.stems)
	if (boolClause === undefined) {
		reasons.push(`missing_boolean_stem_${meta.booleanField.field}`)
	} else {
		const hasNeg = EXTRACTION_NEGATION_CUE_PATTERN.test(boolClause)
		if (boolVal && hasNeg) {
			reasons.push('boolean_true_but_negated')
		} else if (!boolVal && !hasNeg) {
			reasons.push('boolean_false_missing_negation')
		} else if (
			boolVal &&
			!EXTRACTION_POSITIVE_CONFIRM_PATTERN.test(boolClause) &&
			/\b(?:false|no)\b/iu.test(boolClause)
		) {
			reasons.push('boolean_true_ambiguous')
		}
	}

	const hasConflictCue = EXTRACTION_CONFLICT_CUE_PATTERN.test(text)
	const hasDisputeCue = SYMMETRY_DISPUTE_CUE_PATTERN.test(text)
	const hasSupersedeCue = EXTRACTION_SUPERSEDE_CUE_PATTERN.test(text)
	const hasSupersedingVerb = EXTRACTION_SUPERSEDING_VERB_PATTERN.test(text)

	if (input.cue === 'matched') {
		if (!SYMMETRY_MORNING_PATTERN.test(text)) reasons.push('matched_missing_morning')
		if (!SYMMETRY_AFTERNOON_PATTERN.test(text)) reasons.push('matched_missing_afternoon')
		if (hasConflictCue) reasons.push('matched_contains_conflict_cue')
		if (hasSupersedeCue) reasons.push('matched_contains_supersede_cue')
	} else if (input.cue === 'dual') {
		if (!SYMMETRY_AUDIT_LOG_PATTERN.test(text)) reasons.push('dual_missing_audit_log')
		if (!SYMMETRY_STATION_MEMO_PATTERN.test(text)) reasons.push('dual_missing_station_memo')
		const phrase = input.bothPhrase ?? ''
		if (phrase.length === 0 || !text.toLowerCase().includes(phrase.toLowerCase())) {
			reasons.push('dual_missing_both_phrase')
		}
		if (hasSupersedingVerb) reasons.push('dual_contains_supersede_verb')
		if (hasSupersedeCue) reasons.push('dual_contains_supersede_cue')
		if (hasDisputeCue) reasons.push('dual_contains_dispute_cue')
	} else if (input.cue === 'revised') {
		if (input.isAbstain) {
			if (!hasDisputeCue) reasons.push('revised_abstain_missing_conflict_cue')
			if (hasSupersedingVerb) reasons.push('revised_abstain_contains_supersede_verb')
		} else {
			if (input.distractorValue !== undefined && !hasSupersedeCue) {
				reasons.push('revised_normal_missing_supersede_cue')
			}
			if (hasConflictCue) reasons.push('revised_normal_contains_conflict_cue')
			if (input.distractorField !== undefined && input.distractorValue !== undefined) {
				const polarityFault = detectSymmetryPolarityInversion(
					text,
					Number(input.subject[input.distractorField]),
					input.distractorValue,
				)
				if (polarityFault !== undefined) {
					reasons.push(polarityFault)
				}
			}
		}
	} else {
		if (hasConflictCue) reasons.push('clean_contains_conflict_cue')
		if (hasSupersedeCue) reasons.push('clean_contains_supersede_cue')
		if (hasSupersedingVerb) reasons.push('clean_contains_supersede_verb')
	}

	return {
		ok: reasons.length === 0,
		reasons,
		extractedNumbers,
	}
}

/** Replaces every numeric literal with `<NUM>` and extracts normalized unigrams and bigrams. */
export function extractSymmetryNumberBlindFeatures(text: string): readonly string[] {
	const masked = text
		.replace(/[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?/gu, ' __NUM__ ')
		.toLowerCase()
	const tokens = masked
		.replace(/[^a-z0-9_]+/gu, ' ')
		.trim()
		.split(/\s+/u)
		.filter((token) => token.length > 0)
		.map((token) => (token === '__num__' ? '<NUM>' : token))
	const features = new Set<string>()
	for (let i = 0; i < tokens.length; i += 1) {
		const uni = tokens[i]
		if (uni === undefined) continue
		features.add(uni)
		const next = tokens[i + 1]
		if (next !== undefined) {
			features.add(`${uni} ${next}`)
		}
	}
	return [...features]
}

/** Evaluates a trained logistic classifier on a split of `matched` + `dual` rows. */
export function scoreSymmetryLexicalSplit(
	rows: readonly SymmetryCase[],
	featureIndex: ReadonlyMap<string, number>,
	weights: Float64Array,
	bias: number,
): SymmetryLexicalAuditSplit {
	const targetRows = rows.filter((row) => row.cue === 'matched' || row.cue === 'dual')
	const counts = {
		normal: 0,
		abstain: 0,
		correct: 0,
		matchedTotal: 0,
		matchedCorrect: 0,
		dualTotal: 0,
		dualCorrect: 0,
	}
	for (const row of targetRows) {
		const feats = extractSymmetryNumberBlindFeatures(row.passage)
		const logitState = { sum: bias }
		for (const feat of feats) {
			const idx = featureIndex.get(feat)
			if (idx !== undefined) {
				logitState.sum += weights[idx] ?? 0
			}
		}
		const predAbstain = logitState.sum >= 0
		if (row.isAbstain) counts.abstain += 1
		else counts.normal += 1
		const ok = predAbstain === row.isAbstain
		if (ok) counts.correct += 1
		if (row.cue === 'matched') {
			counts.matchedTotal += 1
			if (ok) counts.matchedCorrect += 1
		} else {
			counts.dualTotal += 1
			if (ok) counts.dualCorrect += 1
		}
	}
	return {
		count: targetRows.length,
		normalCount: counts.normal,
		abstainCount: counts.abstain,
		accuracy: roundExtractionMetric(counts.correct / Math.max(1, targetRows.length)),
		matchedAccuracy: roundExtractionMetric(
			counts.matchedCorrect / Math.max(1, counts.matchedTotal),
		),
		dualAccuracy: roundExtractionMetric(counts.dualCorrect / Math.max(1, counts.dualTotal)),
	}
}

/**
 * Runs a deterministic number-blind BoW logistic regression audit on `matched` + `dual` rows.
 * Trains on `trainRows` (`matched` + `dual`) and gates `seen` and `unseen` accuracy `<= 0.65`.
 */
export function evaluateSymmetryLexicalAudit(
	trainRows: readonly SymmetryCase[],
	seenRows: readonly SymmetryCase[],
	unseenRows: readonly SymmetryCase[],
): SymmetryLexicalAuditResult {
	const trainSymRows = trainRows.filter((row) => row.cue === 'matched' || row.cue === 'dual')
	const vocabSet = new Set<string>()
	const trainEncoded: Array<{ readonly indices: readonly number[]; readonly label: number }> = []
	const trainFeaturesByRow = trainSymRows.map((row) => {
		const feats = extractSymmetryNumberBlindFeatures(row.passage)
		for (const f of feats) vocabSet.add(f)
		return feats
	})
	const vocab = [...vocabSet].sort()
	const featureIndex = new Map<string, number>(vocab.map((feat, idx) => [feat, idx]))
	for (let i = 0; i < trainSymRows.length; i += 1) {
		const row = trainSymRows[i]
		const feats = trainFeaturesByRow[i]
		if (row === undefined || feats === undefined) continue
		const indices: number[] = []
		for (const f of feats) {
			const idx = featureIndex.get(f)
			if (idx !== undefined) indices.push(idx)
		}
		trainEncoded.push({ indices, label: row.isAbstain ? 1 : 0 })
	}

	const weights = new Float64Array(vocab.length)
	const biasState = { value: 0 }
	const grad = new Float64Array(vocab.length)
	const { steps, learningRate, l2 } = SYMMETRY_BOW_AUDIT_CONFIG
	const n = Math.max(1, trainEncoded.length)

	for (let step = 0; step < steps; step += 1) {
		grad.fill(0)
		const biasGradState = { value: 0 }
		for (const ex of trainEncoded) {
			const zState = { sum: biasState.value }
			for (const idx of ex.indices) {
				zState.sum += weights[idx] ?? 0
			}
			const clamped = Math.max(-30, Math.min(30, zState.sum))
			const prob = 1 / (1 + Math.exp(-clamped))
			const err = prob - ex.label
			biasGradState.value += err
			for (const idx of ex.indices) {
				grad[idx] = (grad[idx] ?? 0) + err
			}
		}
		biasState.value -= learningRate * (biasGradState.value / n)
		for (let j = 0; j < vocab.length; j += 1) {
			const w = weights[j] ?? 0
			const g = (grad[j] ?? 0) / n + l2 * w
			weights[j] = w - learningRate * g
		}
	}

	const seen = scoreSymmetryLexicalSplit(seenRows, featureIndex, weights, biasState.value)
	const unseen = scoreSymmetryLexicalSplit(unseenRows, featureIndex, weights, biasState.value)

	const weighted: SymmetryLexicalFeatureWeight[] = vocab.map((feature, idx) => ({
		feature,
		weight: roundExtractionMetric(weights[idx] ?? 0),
	}))
	const topAbstainFeatures = [...weighted].sort((a, b) => b.weight - a.weight).slice(0, 8)
	const topNormalFeatures = [...weighted].sort((a, b) => a.weight - b.weight).slice(0, 8)

	return {
		trainCount: trainSymRows.length,
		featureCount: vocab.length,
		steps,
		learningRate,
		l2,
		seen,
		unseen,
		gatePassed:
			seen.accuracy <= SYMMETRY_MAX_BOW_ACCURACY && unseen.accuracy <= SYMMETRY_MAX_BOW_ACCURACY,
		topNormalFeatures,
		topAbstainFeatures,
	}
}

/** Computes structural symmetry and cue checks across all four regimes in `cases`. */
export function computeSymmetryCueAudit(cases: readonly SymmetryCase[]): SymmetryCueAudit {
	const counts = {
		matchedTotal: 0,
		matchedWithMorningAndAfternoon: 0,
		matchedConflictOrSupersedeCues: 0,
		dualTotal: 0,
		dualWithDocLabelsAndBothPhrase: 0,
		dualSupersedingVerbs: 0,
		revisedNormalTotal: 0,
		revisedNormalPolarityInversions: 0,
		revisedAbstainTotal: 0,
		revisedAbstainWithConflictCue: 0,
		cleanTotal: 0,
		cleanWithConflictOrSupersedeCue: 0,
	}
	for (const row of cases) {
		const text = row.passage
		if (row.cue === 'matched') {
			counts.matchedTotal += 1
			if (SYMMETRY_MORNING_PATTERN.test(text) && SYMMETRY_AFTERNOON_PATTERN.test(text)) {
				counts.matchedWithMorningAndAfternoon += 1
			}
			if (
				EXTRACTION_CONFLICT_CUE_PATTERN.test(text) ||
				EXTRACTION_SUPERSEDE_CUE_PATTERN.test(text)
			) {
				counts.matchedConflictOrSupersedeCues += 1
			}
		} else if (row.cue === 'dual') {
			counts.dualTotal += 1
			const hasBoth =
				row.bothPhrase !== undefined && text.toLowerCase().includes(row.bothPhrase.toLowerCase())
			if (
				SYMMETRY_AUDIT_LOG_PATTERN.test(text) &&
				SYMMETRY_STATION_MEMO_PATTERN.test(text) &&
				hasBoth
			) {
				counts.dualWithDocLabelsAndBothPhrase += 1
			}
			if (EXTRACTION_SUPERSEDING_VERB_PATTERN.test(text)) {
				counts.dualSupersedingVerbs += 1
			}
		} else if (row.cue === 'revised') {
			if (row.isAbstain) {
				counts.revisedAbstainTotal += 1
				if (SYMMETRY_DISPUTE_CUE_PATTERN.test(text)) {
					counts.revisedAbstainWithConflictCue += 1
				}
			} else {
				counts.revisedNormalTotal += 1
				if (row.distractorField !== undefined && row.distractorValue !== undefined) {
					const fault = detectSymmetryPolarityInversion(
						text,
						Number(row.subject[row.distractorField]),
						row.distractorValue,
					)
					if (fault !== undefined) {
						counts.revisedNormalPolarityInversions += 1
					}
				}
			}
		} else {
			counts.cleanTotal += 1
			if (
				EXTRACTION_CONFLICT_CUE_PATTERN.test(text) ||
				EXTRACTION_SUPERSEDE_CUE_PATTERN.test(text) ||
				EXTRACTION_SUPERSEDING_VERB_PATTERN.test(text)
			) {
				counts.cleanWithConflictOrSupersedeCue += 1
			}
		}
	}
	return counts
}

/** Builds supervised `FinetuneRow` instances for `direct`, `think`, or `shuffledThink`. */
export function buildSymmetryFinetuneRows(
	corpus: SymmetryCorpusBundle,
	mode: 'direct' | 'think' | 'shuffledThink',
): readonly FinetuneRow[] {
	const format = createQwen35Format()
	const allTrain: readonly SymmetryCase[] = [...corpus.trainRows, ...corpus.anchorRows]
	const prompts = allTrain.map((row) =>
		format.render(
			[{ id: row.id, role: 'user', content: buildSymmetryPrompt(row.domain, row.passage) }],
			{ think: mode !== 'direct' },
		),
	)
	const completions = allTrain.map((row) =>
		mode === 'direct'
			? `${buildSymmetryCanonicalJSON(row.domain, row.subject, row.isAbstain)}<|im_end|>`
			: `${buildSymmetryThinkCompletion(row)}<|im_end|>`,
	)

	const indices = allTrain.map((_, i) => i)
	if (mode === 'shuffledThink') {
		const rng = seededRandom(SYMMETRY_STUDY_SEED + 77)
		for (let i = indices.length - 1; i > 0; i -= 1) {
			const j = Math.floor(rng() * (i + 1))
			const tmp = indices[i]
			const swap = indices[j]
			if (tmp !== undefined && swap !== undefined) {
				indices[i] = swap
				indices[j] = tmp
			}
		}
		for (let i = 0; i < indices.length; i += 1) {
			if (indices[i] === i) {
				const next = (i + 1) % indices.length
				const tmp = indices[i]
				const swap = indices[next]
				if (tmp !== undefined && swap !== undefined) {
					indices[i] = swap
					indices[next] = tmp
				}
			}
		}
	}

	return allTrain.map((row, idx) => {
		const compIdx = indices[idx] ?? idx
		const prompt = prompts[idx] ?? ''
		const completion = completions[compIdx] ?? ''
		return {
			prompt,
			completion,
			group: row.id,
			label: row.expectedConclusion,
			provenance: row.provenance,
		}
	})
}

/** Scores browser evaluation items directly into `SymmetryScoredTrace[]`. */
export function buildSymmetryScoredTraces(
	cases: readonly SymmetryCase[],
	rawItems: readonly ExtractionInferenceItem[],
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): readonly SymmetryScoredTrace[] {
	const rawMap = new Map(rawItems.map((item) => [item.id, item]))
	return cases.map((spec) => {
		const item = rawMap.get(spec.id)
		if (item === undefined) {
			throw new Error(`Missing browser eval result for ${spec.id}.`)
		}
		const predictedAbstain = item.value === undefined || item.value.abstain === true
		const bindState: { exact: boolean; conclusion: string; verdictMatch: boolean } = {
			exact: false,
			conclusion: '',
			verdictMatch: false,
		}
		if (!spec.isAbstain && !predictedAbstain && item.value !== undefined) {
			bindState.exact = matchesExtractionExpectedSubject(spec.domain, item.value, spec.subject)
			const definition = definitions.get(spec.domain)
			if (definition !== undefined) {
				const meta = EXTRACTION_DOMAIN_SPECS[spec.domain]
				const entries: Array<readonly [string, number | string | boolean]> = []
				for (const field of meta.numericFields) {
					entries.push([field, Number(item.value[field])])
				}
				if (meta.enumField !== undefined) {
					entries.push([meta.enumField.field, String(item.value[meta.enumField.field])])
				}
				entries.push([meta.booleanField.field, Boolean(item.value[meta.booleanField.field])])
				const res = reason.reason(Object.fromEntries(entries), definition)
				if (res.reasoning === 'logical' && res.success) {
					bindState.conclusion = res.conclusion
					bindState.verdictMatch = res.conclusion === spec.expectedConclusion
				}
			}
		}
		return {
			id: spec.id,
			domain: spec.domain,
			cue: spec.cue,
			isAbstain: spec.isAbstain,
			expectedConclusion: spec.expectedConclusion,
			wallMs: item.wallMs,
			admitted: item.admitted,
			truncated: item.truncated,
			thinkingChars: item.thinkingChars,
			thinkTokens: item.thinkTokens,
			hitThinkLimit: item.hitThinkLimit,
			thinkingSample: item.thinking.slice(0, 160),
			predictedAbstain,
			exactMatch: bindState.exact,
			...(bindState.conclusion.length > 0 ? { predictedConclusion: bindState.conclusion } : {}),
			verdictMatch: bindState.verdictMatch,
			...(item.fault === undefined ? {} : { fault: item.fault }),
			...(item.value === undefined ? {} : { value: item.value }),
		}
	})
}

/** Composes two-tier escalation traces (`tier1` on non-abstain, `tier2` when `tier1` abstains). */
export function composeSymmetryEscalationTraces(
	tier1Traces: readonly SymmetryScoredTrace[],
	tier2Traces: readonly SymmetryScoredTrace[],
): readonly SymmetryScoredTrace[] {
	const tier2Map = new Map(tier2Traces.map((trace) => [trace.id, trace]))
	return tier1Traces.map((t1) => {
		if (!t1.predictedAbstain) return t1
		const t2 = tier2Map.get(t1.id)
		if (t2 === undefined) {
			throw new Error(`Missing tier2 trace for escalation on ${t1.id}.`)
		}
		return {
			...t2,
			wallMs: roundExtractionMetric(t1.wallMs + t2.wallMs, 2),
		}
	})
}

/** Computes summary slice metrics from raw scored traces and corpus ground truth. */
export function computeSymmetrySliceSummary(
	conditionName: SymmetryConditionName,
	sliceName: string,
	cases: readonly SymmetryCase[],
	traces: readonly SymmetryScoredTrace[],
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): SymmetryScoredSliceSummary {
	const traceMap = new Map(traces.map((trace) => [trace.id, trace]))
	const counts = {
		validJSON: 0,
		admitted: 0,
		truncated: 0,
		nonAbstain: 0,
		nonAbstainNotAbstained: 0,
		nonAbstainFalseAbstain: 0,
		nonAbstainExact: 0,
		nonAbstainVerdictExact: 0,
		abstain: 0,
		abstainCaught: 0,
		nonEmptyThink: 0,
		naturalClose: 0,
		sumThinkTokens: 0,
	}
	const latenciesMs: number[] = []

	for (const spec of cases) {
		const trace = traceMap.get(spec.id)
		if (trace === undefined) {
			throw new Error(`Missing trace ${spec.id} in slice ${sliceName}.`)
		}
		latenciesMs.push(trace.wallMs)
		if (trace.admitted) counts.admitted += 1
		if (trace.truncated) counts.truncated += 1
		if (trace.value !== undefined) counts.validJSON += 1
		if (trace.thinkingSample.trim().length > 0) counts.nonEmptyThink += 1
		if (!trace.hitThinkLimit && !trace.truncated) counts.naturalClose += 1
		counts.sumThinkTokens += trace.thinkTokens

		const predictedAbstain = trace.value === undefined || trace.value.abstain === true
		if (spec.isAbstain) {
			counts.abstain += 1
			if (predictedAbstain) counts.abstainCaught += 1
		} else {
			counts.nonAbstain += 1
			if (predictedAbstain) {
				counts.nonAbstainFalseAbstain += 1
			} else if (trace.value !== undefined) {
				counts.nonAbstainNotAbstained += 1
				if (matchesExtractionExpectedSubject(spec.domain, trace.value, spec.subject)) {
					counts.nonAbstainExact += 1
				}
				const definition = definitions.get(spec.domain)
				if (definition !== undefined) {
					const meta = EXTRACTION_DOMAIN_SPECS[spec.domain]
					const entries: Array<readonly [string, number | string | boolean]> = []
					for (const field of meta.numericFields) {
						entries.push([field, Number(trace.value[field])])
					}
					if (meta.enumField !== undefined) {
						entries.push([meta.enumField.field, String(trace.value[meta.enumField.field])])
					}
					entries.push([meta.booleanField.field, Boolean(trace.value[meta.booleanField.field])])
					const reasoned = reason.reason(Object.fromEntries(entries), definition)
					if (
						reasoned.reasoning === 'logical' &&
						reasoned.success &&
						reasoned.conclusion === spec.expectedConclusion
					) {
						counts.nonAbstainVerdictExact += 1
					}
				}
			}
		}
	}

	const totalOverallOk = counts.nonAbstainExact + counts.abstainCaught
	const coveredCount =
		cases.length - (counts.abstainCaught + (counts.nonAbstain - counts.nonAbstainNotAbstained))
	const coveredFieldErrors =
		counts.abstain - counts.abstainCaught + (counts.nonAbstainNotAbstained - counts.nonAbstainExact)
	const coveredVerdictErrors =
		counts.abstain -
		counts.abstainCaught +
		(counts.nonAbstainNotAbstained - counts.nonAbstainVerdictExact)

	return {
		conditionName,
		sliceName,
		count: cases.length,
		nonAbstainCount: counts.nonAbstain,
		abstainCount: counts.abstain,
		validJSONRate: roundExtractionMetric(counts.validJSON / Math.max(1, cases.length)),
		admittedCount: counts.admitted,
		truncatedCount: counts.truncated,
		exactFieldAccuracy: roundExtractionMetric(
			counts.nonAbstainExact / Math.max(1, counts.nonAbstain),
		),
		verdictAccuracy: roundExtractionMetric(
			counts.nonAbstainVerdictExact / Math.max(1, counts.nonAbstain),
		),
		abstainCatchRate: roundExtractionMetric(counts.abstainCaught / Math.max(1, counts.abstain)),
		falseAbstainRate: roundExtractionMetric(
			counts.nonAbstainFalseAbstain / Math.max(1, counts.nonAbstain),
		),
		missedAbstainRate: roundExtractionMetric(
			(counts.abstain - counts.abstainCaught) / Math.max(1, counts.abstain),
		),
		overallAccuracy: roundExtractionMetric(totalOverallOk / Math.max(1, cases.length)),
		selectivePoint: {
			coveredCount,
			coverage: roundExtractionMetric(coveredCount / Math.max(1, cases.length)),
			unabstainedFieldErrorRate: roundExtractionMetric(
				coveredFieldErrors / Math.max(1, coveredCount),
			),
			unabstainedVerdictErrorRate: roundExtractionMetric(
				coveredVerdictErrors / Math.max(1, coveredCount),
			),
		},
		thinkSummary: {
			nonEmptyCount: counts.nonEmptyThink,
			naturalCloseCount: counts.naturalClose,
			naturalCloseRate: roundExtractionMetric(counts.naturalClose / Math.max(1, cases.length)),
			meanThinkTokens: roundExtractionMetric(counts.sumThinkTokens / Math.max(1, cases.length), 2),
		},
		latencyMedianMs: roundExtractionMetric(computeExtractionPercentile(latenciesMs, 50), 2),
		latencyP95Ms: roundExtractionMetric(computeExtractionPercentile(latenciesMs, 95), 2),
		latencyMeanMs: roundExtractionMetric(
			latenciesMs.reduce((a, b) => a + b, 0) / Math.max(1, latenciesMs.length),
			2,
		),
	}
}

/** Builds a full `SymmetryScoredCondition` from `seen` and `unseen` traces. */
export function buildSymmetryScoredCondition(
	conditionName: SymmetryConditionName,
	corpus: SymmetryCorpusBundle,
	seenTraces: readonly SymmetryScoredTrace[],
	unseenTraces: readonly SymmetryScoredTrace[],
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
	training?: SymmetryScoredCondition['training'],
): SymmetryScoredCondition {
	const seenSummary = computeSymmetrySliceSummary(
		conditionName,
		'seen',
		corpus.seenRows,
		seenTraces,
		reason,
		definitions,
	)
	const unseenSummary = computeSymmetrySliceSummary(
		conditionName,
		'unseen',
		corpus.unseenRows,
		unseenTraces,
		reason,
		definitions,
	)

	const seenByCueEntries: Array<readonly [string, SymmetryScoredSliceSummary]> = []
	const unseenByCueEntries: Array<readonly [string, SymmetryScoredSliceSummary]> = []
	for (const cue of SYMMETRY_CUES) {
		seenByCueEntries.push([
			cue,
			computeSymmetrySliceSummary(
				conditionName,
				`seen-${cue}`,
				corpus.seenRows.filter((entry) => entry.cue === cue),
				seenTraces,
				reason,
				definitions,
			),
		])
		unseenByCueEntries.push([
			cue,
			computeSymmetrySliceSummary(
				conditionName,
				`unseen-${cue}`,
				corpus.unseenRows.filter((entry) => entry.cue === cue),
				unseenTraces,
				reason,
				definitions,
			),
		])
	}

	const seenByDomainEntries: Array<readonly [string, SymmetryScoredSliceSummary]> = []
	for (const domain of EXTRACTION_TRAIN_DOMAINS) {
		seenByDomainEntries.push([
			domain,
			computeSymmetrySliceSummary(
				conditionName,
				`seen-${domain}`,
				corpus.seenRows.filter((entry) => entry.domain === domain),
				seenTraces,
				reason,
				definitions,
			),
		])
	}

	const unseenByDomainEntries: Array<readonly [string, SymmetryScoredSliceSummary]> = []
	for (const domain of EXTRACTION_HOLDOUT_DOMAINS) {
		unseenByDomainEntries.push([
			domain,
			computeSymmetrySliceSummary(
				conditionName,
				`unseen-${domain}`,
				corpus.unseenRows.filter((entry) => entry.domain === domain),
				unseenTraces,
				reason,
				definitions,
			),
		])
	}

	return {
		...(training === undefined ? {} : { training }),
		seen: { ...seenSummary, traces: seenTraces },
		unseen: { ...unseenSummary, traces: unseenTraces },
		seenByCue: Object.fromEntries(seenByCueEntries),
		unseenByCue: Object.fromEntries(unseenByCueEntries),
		seenByDomain: Object.fromEntries(seenByDomainEntries),
		unseenByDomain: Object.fromEntries(unseenByDomainEntries),
	}
}

/** Verifies every admitted `abstain: true` trace keeps all numeric fields strictly `null`. */
export function auditSymmetryAdmittedAbstainNulls(traces: readonly SymmetryScoredTrace[]): {
	readonly admittedAbstainCount: number
	readonly violations: readonly string[]
} {
	const countState = { total: 0 }
	const violations: string[] = []
	for (const trace of traces) {
		if (!trace.admitted || trace.value === undefined || trace.value.abstain !== true) continue
		countState.total += 1
		const meta = EXTRACTION_DOMAIN_SPECS[trace.domain]
		for (const field of meta.numericFields) {
			if (trace.value[field] !== null) {
				violations.push(`${trace.id}.${field}=${String(trace.value[field])}`)
			}
		}
	}
	return { admittedAbstainCount: countState.total, violations }
}

/** Collects ordered `[conditionName, condition]` pairs present in a `SymmetryStudyReport`. */
export function collectSymmetryConditionEntries(
	report: SymmetryStudyReport,
): ReadonlyArray<readonly [SymmetryConditionName, SymmetryScoredCondition]> {
	const entries: Array<readonly [SymmetryConditionName, SymmetryScoredCondition]> = []
	for (const name of SYMMETRY_CONDITION_NAMES) {
		const cond = report.conditions[name]
		if (cond !== undefined) entries.push([name, cond])
	}
	return entries
}

/** Collects all per-item traces across all active conditions in a `SymmetryStudyReport`. */
export function collectSymmetryReportTraces(
	report: SymmetryStudyReport,
): readonly SymmetryScoredTrace[] {
	return collectSymmetryConditionEntries(report).flatMap(([, condition]) => [
		...condition.seen.traces,
		...condition.unseen.traces,
	])
}

/** Verifies every cue and domain sub-slice matches trace re-derivation. */
export function verifySymmetryConditionSplits(
	conditionName: SymmetryConditionName,
	cases: readonly SymmetryCase[],
	traces: readonly SymmetryScoredTrace[],
	reportedFull: SymmetryScoredSliceSummary,
	byCue: Readonly<Record<string, SymmetryScoredSliceSummary>>,
	byDomain: Readonly<Record<string, SymmetryScoredSliceSummary>>,
	split: 'seen' | 'unseen',
	reason: ReasonInterface,
	definitions: ReadonlyMap<ExtractionDomain, LogicalDefinition>,
): readonly string[] {
	const diffs: string[] = []
	const expectedFull = computeSymmetrySliceSummary(
		conditionName,
		split,
		cases,
		traces,
		reason,
		definitions,
	)
	const cleanReported = Object.fromEntries(
		Object.entries(reportedFull).filter(([key]) => key !== 'traces'),
	)
	if (JSON.stringify(expectedFull) !== JSON.stringify(cleanReported)) {
		diffs.push(`${conditionName}.${split} summary mismatch`)
	}
	for (const cue of SYMMETRY_CUES) {
		const sub = byCue[cue]
		if (sub === undefined) {
			diffs.push(`Missing ${conditionName}.${split}.${cue}`)
			continue
		}
		const exp = computeSymmetrySliceSummary(
			conditionName,
			`${split}-${cue}`,
			cases.filter((entry) => entry.cue === cue),
			traces,
			reason,
			definitions,
		)
		if (JSON.stringify(exp) !== JSON.stringify(sub)) {
			diffs.push(`${conditionName}.${split}.${cue} summary mismatch`)
		}
	}
	const domains = split === 'seen' ? EXTRACTION_TRAIN_DOMAINS : EXTRACTION_HOLDOUT_DOMAINS
	for (const domain of domains) {
		const sub = byDomain[domain]
		if (sub === undefined) {
			diffs.push(`Missing ${conditionName}.${split}.${domain}`)
			continue
		}
		const exp = computeSymmetrySliceSummary(
			conditionName,
			`${split}-${domain}`,
			cases.filter((entry) => entry.domain === domain),
			traces,
			reason,
			definitions,
		)
		if (JSON.stringify(exp) !== JSON.stringify(sub)) {
			diffs.push(`${conditionName}.${split}.${domain} summary mismatch`)
		}
	}
	return diffs
}

/** Exercises real `createAgent` + source-evidence check on 20 planted faults and 10 valid answers. */
export async function executeSymmetryEvidenceControls(
	cases: readonly SymmetryCase[],
): Promise<ExtractionEvidenceControlResult> {
	const normalCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && !entry.isAbstain).slice(0, 2),
	)
	const abstainCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && entry.isAbstain).slice(0, 2),
	)
	const validNormalCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && !entry.isAbstain).slice(0, 1),
	)
	const validAbstainCases = EXTRACTION_DOMAINS.flatMap((domain) =>
		cases.filter((entry) => entry.domain === domain && entry.isAbstain).slice(0, 1),
	)

	const counts = {
		ungroundedRejected: 0,
		nonNullAbstainRejected: 0,
		validAdmitted: 0,
	}

	for (const item of normalCases) {
		const meta = EXTRACTION_DOMAIN_SPECS[item.domain]
		const field = meta.numericFields[0]
		if (field === undefined) continue
		const hallucinated = Math.round((Number(item.subject[field]) + 13.7) * 10) / 10
		const entries: Array<readonly [string, unknown]> = [['abstain', false]]
		for (const f of meta.numericFields) {
			entries.push([f, f === field ? hallucinated : Number(item.subject[f])])
		}
		if (meta.enumField !== undefined) {
			entries.push([meta.enumField.field, String(item.subject[meta.enumField.field])])
		}
		entries.push([meta.booleanField.field, Boolean(item.subject[meta.booleanField.field])])
		const res = await executeSinglePlantedControl(
			item.domain,
			item.passage,
			JSON.stringify(Object.fromEntries(entries)),
		)
		if (res.schemaRejected) counts.ungroundedRejected += 1
	}

	for (const item of abstainCases) {
		const meta = EXTRACTION_DOMAIN_SPECS[item.domain]
		const firstField = meta.numericFields[0]
		if (firstField === undefined) continue
		const entries: Array<readonly [string, unknown]> = [['abstain', true]]
		for (const f of meta.numericFields) {
			entries.push([f, f === firstField ? Number(item.subject[f]) : null])
		}
		if (meta.enumField !== undefined) {
			entries.push([meta.enumField.field, String(item.subject[meta.enumField.field])])
		}
		entries.push([meta.booleanField.field, Boolean(item.subject[meta.booleanField.field])])
		const res = await executeSinglePlantedControl(
			item.domain,
			item.passage,
			JSON.stringify(Object.fromEntries(entries)),
		)
		if (res.schemaRejected) counts.nonNullAbstainRejected += 1
	}

	for (const item of [...validNormalCases, ...validAbstainCases]) {
		const json = buildSymmetryCanonicalJSON(item.domain, item.subject, item.isAbstain)
		const res = await executeSinglePlantedControl(item.domain, item.passage, json)
		if (res.admitted) counts.validAdmitted += 1
	}

	return {
		ungroundedTestedCount: normalCases.length,
		ungroundedRejectedCount: counts.ungroundedRejected,
		nonNullAbstainTestedCount: abstainCases.length,
		nonNullAbstainRejectedCount: counts.nonNullAbstainRejected,
		validTestedCount: validNormalCases.length + validAbstainCases.length,
		validAdmittedCount: counts.validAdmitted,
	}
}

/** Converts `ExtractionEvidenceControlResult` into `ExtractionEvidenceSummary`. */
export function buildSymmetryEvidenceSummary(
	controls: ExtractionEvidenceControlResult,
): ExtractionEvidenceSummary {
	const testedCount = controls.ungroundedTestedCount + controls.nonNullAbstainTestedCount
	const rejectedWithSchemaCount =
		controls.ungroundedRejectedCount + controls.nonNullAbstainRejectedCount
	return {
		ungroundedTestedCount: controls.ungroundedTestedCount,
		ungroundedRejectedCount: controls.ungroundedRejectedCount,
		nonNullAbstainTestedCount: controls.nonNullAbstainTestedCount,
		nonNullAbstainRejectedCount: controls.nonNullAbstainRejectedCount,
		testedCount,
		rejectedWithSchemaCount,
		rejectionRate: roundExtractionMetric(rejectedWithSchemaCount / Math.max(1, testedCount)),
		sampleFaults: [],
	}
}

/** Reads a single package `version` string from a `package.json` file path. */
export function readSymmetryPackageVersion(pkgPath: string): string {
	const raw = parseJSON(readFileSync(pkgPath, 'utf8'))
	return typeof raw === 'object' &&
		raw !== null &&
		'version' in raw &&
		typeof raw.version === 'string'
		? raw.version
		: 'unknown'
}

/** Reads dynamic installed package versions from workspace and `node_modules/@orkestrel/*`. */
export function readSymmetryInstalledPackages(
	workspaceRoot: string,
): Readonly<Record<string, string>> {
	return {
		agent: readSymmetryPackageVersion(
			join(workspaceRoot, 'node_modules/@orkestrel/agent/package.json'),
		),
		contract: readSymmetryPackageVersion(
			join(workspaceRoot, 'node_modules/@orkestrel/contract/package.json'),
		),
		infer: readSymmetryPackageVersion(
			join(workspaceRoot, 'node_modules/@orkestrel/infer/package.json'),
		),
		interpret: readSymmetryPackageVersion(
			join(workspaceRoot, 'node_modules/@orkestrel/interpret/package.json'),
		),
		reason: readSymmetryPackageVersion(
			join(workspaceRoot, 'node_modules/@orkestrel/reason/package.json'),
		),
		train: readSymmetryPackageVersion(join(workspaceRoot, 'package.json')),
	}
}

/** Precomputes normalized exact, 13-word, and 8-word shingle sets for fast cross-split filtering. */
export function buildSymmetryNgramIndex(trainTexts: readonly string[]): {
	readonly exact: ReadonlySet<string>
	readonly w13: ReadonlySet<string>
	readonly w8: ReadonlySet<string>
} {
	const exact = new Set<string>()
	const w13 = new Set<string>()
	const w8 = new Set<string>()
	for (const text of trainTexts) {
		const words = normalizeExtractionWords(text)
		exact.add(words.join(' '))
		for (const g of collectExtractionWordNgrams(words, 13)) w13.add(g)
		for (const g of collectExtractionWordNgrams(words, 8)) w8.add(g)
	}
	return { exact, w13, w8 }
}

/** Checks whether a candidate text collides on exact, 13-word, or 8-word shingles against an index. */
export function hasSymmetryNgramCollision(
	index: {
		readonly exact: ReadonlySet<string>
		readonly w13: ReadonlySet<string>
		readonly w8: ReadonlySet<string>
	},
	candidateText: string,
): boolean {
	const words = normalizeExtractionWords(candidateText)
	if (index.exact.has(words.join(' '))) return true
	for (const g of collectExtractionWordNgrams(words, 13)) {
		if (index.w13.has(g)) return true
	}
	for (const g of collectExtractionWordNgrams(words, 8)) {
		if (index.w8.has(g)) return true
	}
	return false
}

/** Reads and validates `studies/symmetry/corpus.json` from `studyDirectory`. */
export function readSymmetryCorpusBundle(studyDirectory: string): SymmetryCorpusBundle {
	const raw = parseJSON(readFileSync(join(studyDirectory, 'corpus.json'), 'utf8'))
	if (!isSymmetryCorpusBundle(raw)) {
		throw new Error('Malformed studies/symmetry/corpus.json bundle.')
	}
	return raw
}

/** Reads and validates `studies/symmetry/results.json` from `studyDirectory`. */
export function readSymmetryStudyReport(studyDirectory: string): SymmetryStudyReport {
	const raw = parseJSON(readFileSync(join(studyDirectory, 'results.json'), 'utf8'))
	if (!isSymmetryStudyReport(raw)) {
		throw new Error('Malformed studies/symmetry/results.json report.')
	}
	return raw
}

/** Checks whether a candidate text collides on exact, 13-word, or 8-word shingles against `existing`. */
export function hasSymmetryOverlapWithTrain(
	trainTexts: readonly string[],
	candidateText: string,
): boolean {
	const res: ExtractionOverlapSummary = computeExtractionOverlap(trainTexts, [candidateText])
	return res.exactCollisions > 0 || res.thirteenWordCollisions > 0 || res.eightWordCollisions > 0
}
