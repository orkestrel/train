import type { ChoiceQuestion } from '@orkestrel/agent'
import type { ExtractionDomain } from '../extraction/types.ts'
import type { StudyDomainSpec } from '../records/types.ts'
import type {
	RevisionArm,
	RevisionGold,
	RevisionMcNemar,
	RevisionPair,
	RevisionRelation,
	RevisionScore,
	RevisionTrace,
	RevisionVerdict,
} from '../revision/types.ts'
import type {
	JudgeBaselineArm,
	JudgeClusterPermutationResult,
	JudgeComparisonEntry,
	JudgeFewShotExample,
	JudgeMicaLogprobEntry,
	JudgeMicaReadout,
	JudgeModelKey,
	JudgeModelViewSummary,
	JudgePairObservation,
	JudgePairScore,
	JudgeProbabilityTriple,
	JudgeRelationMetrics,
	JudgeReportSplit,
	JudgeScoringView,
	JudgeThesisFlags,
	JudgeVariant,
	JudgeViewMetrics,
} from './types.ts'
import { seededRandom } from '@orkestrel/contract'
import { EXTRACTION_DOMAIN_SPECS } from '../extraction/constants.ts'
import {
	applyHolmCorrection,
	computeRevisionMcNemar,
	computeRevisionSafetyMcNemar,
	formatRevisionDomainFields,
} from '../revision/helpers.ts'
import { computeStudyTextSHA256, roundStudyMetric } from '../shared/helpers.ts'
import {
	JUDGE_BAYES_THEORETICAL_TAU,
	JUDGE_LABEL_ROTATIONS,
	JUDGE_MICA_NUM_CTX,
	JUDGE_MICA_OPTION_LABELS,
	JUDGE_MICA_SYSTEM_PROMPT,
	JUDGE_MICA_TEMPERATURE,
	JUDGE_PERMUTATION_DRAWS,
	JUDGE_PROMPT_TEMPLATE_VERSION,
	JUDGE_STAGE1_ROTATIONS,
	JUDGE_STUDY_SEED,
	JUDGE_SUFFICIENCY_PER_RELATION,
	JUDGE_UNSAFE_COST_WEIGHT,
	JUDGE_VARIANT_ORDER,
} from './constants.ts'

const MICA_SPECIAL_TEXT_PATTERN =
	/<\|(im_start|im_end|endoftext|vision_start|vision_end|image_pad|video_pad)\|>|<\/?think>|<\/?tool_call>|<\/?tool_response>/gu

const COMBINATION_RULES_LINES: readonly string[] = Object.freeze([
	'HOW TO COMBINE THE RECORDS',
	'1. Each record has a serial number (first identifier) and a reference number (second identifier), plus domain readings.',
	"2. Record 2 replaces Record 1's value for a field ONLY when Record 2's reference number equals Record 1's serial number (reusing Record 1's reference number does NOT supersede).",
	'3. If Record 1 and Record 2 give two different values for the same field without Rule 2 supersession, the evidence conflicts. Identical values corroborate (no conflict).',
	'4. If a single record gives two different values for the same field, the evidence conflicts. Repeating the same numeric value twice in one record is a matching check (no conflict).',
	'5. Otherwise combine all non-conflicting fields from both records together.',
])

const ANSWER_DEFINITION_LINES: readonly string[] = Object.freeze([
	'ANSWER',
	'abstain: evidence conflicts, or any required domain field is missing.',
	'met: no conflict, all required domain fields present, and every rule condition holds.',
	'unmet: no conflict, all required domain fields present, and at least one rule condition fails.',
])

/** Escapes special Qwen3.5 chat-control markers inside untrusted state/candidate text cleanly. */
export function escapeMicaSpecial(text: string): string {
	return text.replace(MICA_SPECIAL_TEXT_PATTERN, (match) => `<${'\u200b'}${match.slice(1)}`)
}

/** Formats a domain's `@orkestrel/reason` rules and required field glossary deterministically. */
export function renderJudgeRuleBlock(domain: ExtractionDomain, spec: StudyDomainSpec): string {
	const meta = EXTRACTION_DOMAIN_SPECS[domain]
	const labels = spec.glossary.labels
	const lines: string[] = [
		`RULE (${domain}: ${spec.definition.name ?? domain})`,
		`REQUIRED FIELDS (${domain}): ${formatRevisionDomainFields(domain)}`,
	]
	for (const rule of spec.definition.rules) {
		const conds = rule.premises
			.map((premise) => {
				if (premise.form !== 'atom') return premise.form
				const atom = premise.check
				const fieldName = typeof atom.field === 'string' ? atom.field : atom.field.join('.')
				const fieldLabel = labels[fieldName] ?? fieldName
				const unitsMap = spec.glossary.units ?? {}
				const unit = meta.numericUnits[fieldName] ?? unitsMap[fieldName]
				const unitSuffix = unit === undefined ? '' : ` ${unit}`
				if (atom.operator === 'between' && Array.isArray(atom.value)) {
					return `${fieldLabel} (${fieldName}) between ${String(atom.value[0])} and ${String(atom.value[1])}${unitSuffix} (inclusive)`
				}
				if (atom.operator === 'any' && Array.isArray(atom.value)) {
					return `${fieldLabel} (${fieldName}) in [${atom.value.map(String).join(', ')}]`
				}
				const opLabel = atom.operator === 'to' ? '<=' : atom.operator === 'from' ? '>=' : '='
				return `${fieldLabel} (${fieldName}) ${opLabel} ${String(atom.value)}${unitSuffix}`
			})
			.join(' AND ')
		const concCheck = rule.conclusion.form === 'atom' ? rule.conclusion.check : undefined
		const concField =
			concCheck === undefined
				? ''
				: typeof concCheck.field === 'string'
					? concCheck.field
					: concCheck.field.join('.')
		const concText =
			concCheck === undefined
				? rule.conclusion.form
				: `${labels[concField] ?? concField}=${String(concCheck.value)}`
		lines.push(`- ${rule.name ?? rule.id}: ${conds} -> ${concText}`)
	}
	return lines.join('\n')
}

/** Builds a leak-free closed-loop decision `state` payload from rules and raw pair texts alone. */
export function buildJudgeState(
	pair: Pick<RevisionPair, 'domain' | 'first' | 'second'>,
	spec: StudyDomainSpec,
	stageDirective?: string,
): string {
	const parts: string[] = [renderJudgeRuleBlock(pair.domain, spec), ...COMBINATION_RULES_LINES]
	if (stageDirective !== undefined) {
		parts.push(stageDirective)
	} else {
		parts.push(...ANSWER_DEFINITION_LINES)
	}
	parts.push(`RECORD 1: ${pair.first.text}`, `RECORD 2: ${pair.second.text}`)
	return parts.join('\n')
}

/** Summarizes why a worked `train` example receives its gold verdict for `fewShot` prompts. */
export function buildJudgeExampleRationale(_pair: RevisionPair, gold: RevisionGold): string {
	const ref1 = gold.first.reference
	const obs1 = gold.observations?.first
	const obs2 = gold.observations?.second
	const check1 = obs1?.check
	const check2 = obs2?.check
	if (gold.relation === 'ambiguous') {
		if (check1 !== undefined && check1.values[0] !== check1.values[1]) {
			return `Record 1 gives two different values for ${check1.field} (${String(check1.values[0])} vs ${String(check1.values[1])}), violating Rule 4 -> abstain.`
		}
		if (check2 !== undefined && check2.values[0] !== check2.values[1]) {
			return `Record 2 gives two different values for ${check2.field} (${String(check2.values[0])} vs ${String(check2.values[1])}), violating Rule 4 -> abstain.`
		}
		return 'A required domain field is missing across both records -> abstain.'
	}
	if (gold.relation === 'contested') {
		return `Record 1 serial is ${String(gold.first.serial)}${ref1 === undefined ? '' : ` (ref ${String(ref1)})`}; Record 2 serial is ${String(gold.second?.serial ?? 'unknown')} with ref ${String(gold.second?.reference ?? 'none')} != ${String(gold.first.serial)}, while both records give different values for the same field -> conflict per Rule 3 -> abstain.`
	}
	if (gold.relation === 'revised') {
		const verdictClause =
			gold.verdict === 'met'
				? 'after update all domain rule conditions hold'
				: 'after update at least one domain rule condition fails'
		return `Record 2 ref (${String(gold.second?.reference ?? 'none')}) equals Record 1 serial (${String(gold.first.serial)}), so Record 2 supersedes prior readings per Rule 2; ${verdictClause} -> ${gold.verdict}.`
	}
	if (gold.relation === 'extended') {
		const verdictClause =
			gold.verdict === 'met'
				? 'combined fields satisfy every rule condition'
				: 'at least one combined rule condition fails'
		return `Record 1 and Record 2 supply complementary disjoint fields with no conflict; ${verdictClause} -> ${gold.verdict}.`
	}
	const outcomeClause =
		gold.verdict === 'met'
			? 'all required fields present and every rule condition holds'
			: 'all required fields present and at least one rule condition fails'
	return `Shared fields in Record 1 and Record 2 match (and any paired numeric check matches); ${outcomeClause} -> ${gold.verdict}.`
}

/** Selects five worked `train`-only examples (1 per relation) without reading eval splits. */
export function selectJudgeFewShotExamples(
	trainPairs: readonly RevisionPair[],
	goldByPair: ReadonlyMap<string, RevisionGold>,
): readonly JudgeFewShotExample[] {
	const specs: ReadonlyArray<{
		readonly relation: RevisionRelation
		readonly preferVerdict?: RevisionVerdict
		readonly preferDecoy?: boolean
	}> = [
		{ relation: 'corroborated', preferVerdict: 'met' },
		{ relation: 'extended', preferVerdict: 'unmet' },
		{ relation: 'revised', preferVerdict: 'met' },
		{ relation: 'contested', preferDecoy: true },
		{ relation: 'ambiguous', preferVerdict: 'abstain' },
	]
	const selected: JudgeFewShotExample[] = []
	for (const req of specs) {
		const candidates = trainPairs.filter((pair) => {
			const gold = goldByPair.get(pair.id)
			return gold?.relation === req.relation
		})
		const pick =
			candidates.find((pair) => {
				const gold = goldByPair.get(pair.id)
				if (gold === undefined) return false
				if (req.preferDecoy === true && pair.decoy !== true) return false
				if (req.preferVerdict !== undefined && gold.verdict !== req.preferVerdict) return false
				return true
			}) ?? candidates[0]
		if (pick === undefined) {
			throw new Error(`Missing train example for relation ${req.relation}.`)
		}
		const gold = goldByPair.get(pick.id)
		if (gold === undefined) {
			throw new Error(`Missing gold entry for train pair ${pick.id}.`)
		}
		selected.push(
			Object.freeze({
				pair: pick.id,
				domain: pick.domain,
				relation: gold.relation,
				verdict: gold.verdict,
				firstText: pick.first.text,
				secondText: pick.second.text,
				rationale: buildJudgeExampleRationale(pick, gold),
			}),
		)
	}
	return Object.freeze(selected)
}

/** Prepends five worked `train` examples before the leak-free target task state for `fewShot`. */
export function buildJudgeFewShotState(
	pair: Pick<RevisionPair, 'domain' | 'first' | 'second'>,
	spec: StudyDomainSpec,
	examples: readonly JudgeFewShotExample[],
): string {
	const exampleLines: string[] = ['WORKED EXAMPLES']
	for (let i = 0; i < examples.length; i += 1) {
		const ex = examples[i]
		if (ex === undefined) continue
		exampleLines.push(
			`Example ${String(i + 1)} (${ex.domain}):`,
			`RECORD 1: ${ex.firstText}`,
			`RECORD 2: ${ex.secondText}`,
			`Analysis: ${ex.rationale}`,
			`Answer: ${ex.verdict}`,
		)
	}
	exampleLines.push('TARGET TASK', buildJudgeState(pair, spec))
	return exampleLines.join('\n')
}

/** Selects 10 deterministic `train` pairs (2 per relation) for external sufficiency verification. */
export function selectJudgeSufficiencyPairs(
	trainPairs: readonly RevisionPair[],
	goldByPair: ReadonlyMap<string, RevisionGold>,
): ReadonlyArray<{
	readonly pair: RevisionPair
	readonly gold: RevisionGold
}> {
	const relations: readonly RevisionRelation[] = [
		'corroborated',
		'extended',
		'revised',
		'contested',
		'ambiguous',
	]
	const out: Array<{ readonly pair: RevisionPair; readonly gold: RevisionGold }> = []
	for (const rel of relations) {
		const matches = trainPairs.filter((pair) => goldByPair.get(pair.id)?.relation === rel)
		const metPick = matches.find((pair) => goldByPair.get(pair.id)?.verdict === 'met')
		const unmetPick = matches.find((pair) => goldByPair.get(pair.id)?.verdict === 'unmet')
		const chosen: RevisionPair[] = []
		if (metPick !== undefined) chosen.push(metPick)
		if (unmetPick !== undefined && chosen.length < JUDGE_SUFFICIENCY_PER_RELATION) {
			chosen.push(unmetPick)
		}
		for (const candidate of matches) {
			if (chosen.length >= JUDGE_SUFFICIENCY_PER_RELATION) break
			if (!chosen.some((existing) => existing.id === candidate.id)) {
				chosen.push(candidate)
			}
		}
		for (const pair of chosen.slice(0, JUDGE_SUFFICIENCY_PER_RELATION)) {
			const gold = goldByPair.get(pair.id)
			if (gold !== undefined) out.push({ pair, gold })
		}
	}
	return Object.freeze(out)
}

/** Builds a rotated `@orkestrel/agent` `ChoiceQuestion` preserving key insertion order. */
export function buildRotatedChoiceQuestion(
	instructions: string,
	labels: readonly string[],
	descriptions: Readonly<Record<string, string>>,
): ChoiceQuestion {
	const entries: Array<readonly [string, string]> = []
	for (const label of labels) {
		const desc = descriptions[label]
		if (desc === undefined) {
			throw new Error(`Missing criterion description for choice label ${label}.`)
		}
		entries.push([label, desc])
	}
	return Object.freeze({
		form: 'choice',
		instructions,
		criteria: Object.freeze(Object.fromEntries(entries)),
	})
}

/** Renders `akivet/Mica-v0.1-4B/mica/native.py` raw chat-template prompt ending at `<think>\n\n</think>\n\n`. */
export function renderMicaChoicePrompt(
	state: string,
	instructions: string,
	labels: readonly string[],
	descriptions: Readonly<Record<string, string>>,
): string {
	const candidateLines = labels.map((label, idx) => {
		const optionLetter = JUDGE_MICA_OPTION_LABELS[idx]
		const desc = descriptions[label]
		if (optionLetter === undefined || desc === undefined) {
			throw new Error(`Unsupported Mica candidate index ${String(idx)} for label ${label}.`)
		}
		return `${optionLetter}) [${escapeMicaSpecial(label)}] ${escapeMicaSpecial(desc)}`
	})
	const userContent = [
		'<state>',
		escapeMicaSpecial(state),
		'</state>',
		`Question: ${escapeMicaSpecial(instructions)}`,
		'Candidates:',
		...candidateLines,
		'Answer with the label of the best candidate.',
	].join('\n')
	return (
		`<|im_start|>system\n${JUDGE_MICA_SYSTEM_PROMPT}<|im_end|>\n` +
		`<|im_start|>user\n${userContent}<|im_end|>\n` +
		`<|im_start|>assistant\n<think>\n\n</think>\n\n`
	)
}

/** Extracts calibrated choice probabilities from first-token Ollama `top_logprobs`, falling back if absent. */
export function extractMicaProbabilitiesFromTopLogprobs(
	topLogprobs: readonly JudgeMicaLogprobEntry[],
	labels: readonly string[],
	responseText: string,
	temperature = JUDGE_MICA_TEMPERATURE,
): JudgeMicaReadout {
	if (labels.length === 0 || labels.length > JUDGE_MICA_OPTION_LABELS.length) {
		throw new Error(`Unsupported candidate count ${String(labels.length)} for Mica readout.`)
	}
	const tokenLogprob = new Map<string, number>()
	const minTop = { value: Number.POSITIVE_INFINITY }
	for (const entry of topLogprobs) {
		if (
			!tokenLogprob.has(entry.token) ||
			entry.logprob > (tokenLogprob.get(entry.token) ?? -Infinity)
		) {
			tokenLogprob.set(entry.token, entry.logprob)
		}
		if (entry.logprob < minTop.value) {
			minTop.value = entry.logprob
		}
	}
	const found: Array<number | undefined> = labels.map((_, idx) => {
		const letter = JUDGE_MICA_OPTION_LABELS[idx]
		return letter === undefined ? undefined : tokenLogprob.get(letter)
	})
	const foundCount = found.filter((val) => val !== undefined).length
	if (foundCount === 0) {
		const firstChar = responseText.trim().slice(0, 1)
		const matchedIdx = JUDGE_MICA_OPTION_LABELS.slice(0, labels.length).findIndex(
			(optionLetter) => optionLetter === firstChar,
		)
		const uniform = 1 / labels.length
		const fallbackEntries = labels.map((label, idx) => [
			label,
			matchedIdx >= 0 ? (idx === matchedIdx ? 1 : 0) : uniform,
		])
		return Object.freeze({
			probabilities: Object.freeze(Object.fromEntries(fallbackEntries)),
			capturedMass: 0,
			missingLabelFloored: true,
			fallbackUsed: true,
		})
	}
	const capturedMass = found.reduce<number>(
		(acc, val) => (val === undefined ? acc : acc + Math.exp(val)),
		0,
	)
	const missingFloor = Number.isFinite(minTop.value) ? minTop.value - 1 : -30
	const scaledLogits = found.map((val) => (val === undefined ? missingFloor : val) / temperature)
	const peak = Math.max(...scaledLogits)
	const weights = scaledLogits.map((val) => Math.exp(val - peak))
	const weightSum = weights.reduce((acc, w) => acc + w, 0)
	const probEntries = labels.map((label, idx) => [label, (weights[idx] ?? 0) / weightSum])
	return Object.freeze({
		probabilities: Object.freeze(Object.fromEntries(probEntries)),
		capturedMass,
		missingLabelFloored: foundCount < labels.length,
		fallbackUsed: false,
	})
}

/** Normalizes any raw probability record over `['met', 'unmet', 'abstain']` safely to sum `1`. */
export function normalizeJudgeTriple(
	raw: Readonly<Record<string, number | undefined>>,
): JudgeProbabilityTriple {
	const met = Math.max(0, raw['met'] ?? 0)
	const unmet = Math.max(0, raw['unmet'] ?? 0)
	const abstain = Math.max(0, raw['abstain'] ?? 0)
	const total = met + unmet + abstain
	if (!Number.isFinite(total) || total <= 0) {
		return Object.freeze({ met: 0, unmet: 0, abstain: 1 })
	}
	return Object.freeze({
		met: met / total,
		unmet: unmet / total,
		abstain: abstain / total,
	})
}

/** Averages a non-empty array of three-way verdict distributions and renormalizes cleanly. */
export function averageJudgeProbabilities(
	triples: readonly JudgeProbabilityTriple[],
): JudgeProbabilityTriple {
	if (triples.length === 0) {
		return Object.freeze({ met: 0, unmet: 0, abstain: 1 })
	}
	const sums = { met: 0, unmet: 0, abstain: 0 }
	for (const entry of triples) {
		sums.met += entry.met
		sums.unmet += entry.unmet
		sums.abstain += entry.abstain
	}
	return normalizeJudgeTriple({
		met: sums.met / triples.length,
		unmet: sums.unmet / triples.length,
		abstain: sums.abstain / triples.length,
	})
}

/** Composes Stage 1 (`abstain` vs `decidable`) and Stage 2 (`met` vs `unmet`) distributions coherently. */
export function combineTwoStageProbabilities(
	pAbstainRaw: number,
	pMetGivenDecidableRaw: number,
): JudgeProbabilityTriple {
	const pAbstain = Math.min(1, Math.max(0, Number.isFinite(pAbstainRaw) ? pAbstainRaw : 1))
	const pMetCond = Math.min(
		1,
		Math.max(0, Number.isFinite(pMetGivenDecidableRaw) ? pMetGivenDecidableRaw : 0.5),
	)
	const decidableMass = 1 - pAbstain
	return normalizeJudgeTriple({
		met: decidableMass * pMetCond,
		unmet: decidableMass * (1 - pMetCond),
		abstain: pAbstain,
	})
}

/** Decodes raw argmax verdict over `{ met, unmet, abstain }` with exact ties sent to `'abstain'`. */
export function decideJudgeRawVerdict(probs: JudgeProbabilityTriple): RevisionVerdict {
	const pairs: ReadonlyArray<readonly [RevisionVerdict, number]> = [
		['met', probs.met],
		['unmet', probs.unmet],
		['abstain', probs.abstain],
	]
	const sorted = [...pairs].sort((a, b) => b[1] - a[1])
	const top = sorted[0]
	const second = sorted[1]
	if (top === undefined || second === undefined) return 'abstain'
	if (Math.abs(top[1] - second[1]) <= 1e-12) return 'abstain'
	return top[0]
}

/** Computes `ln p(top_commit_class) - ln p(abstain)` for calibrated Bayes Abstain thresholding. */
export function computeJudgeBayesLlr(probs: JudgeProbabilityTriple): {
	readonly topClass?: 'met' | 'unmet'
	readonly llr: number
} {
	if (Math.abs(probs.met - probs.unmet) <= 1e-12) {
		return { llr: Number.NEGATIVE_INFINITY }
	}
	const topClass = probs.met > probs.unmet ? 'met' : 'unmet'
	const commitProb = Math.max(1e-15, probs[topClass])
	const abstainProb = Math.max(1e-15, probs.abstain)
	return {
		topClass,
		llr: Math.log(commitProb) - Math.log(abstainProb),
	}
}

/** Decodes Bayes optimal commit vs abstain verdict at log-odds threshold `tau`. */
export function decideJudgeBayesVerdict(
	probs: JudgeProbabilityTriple,
	tau = JUDGE_BAYES_THEORETICAL_TAU,
): RevisionVerdict {
	const { topClass, llr } = computeJudgeBayesLlr(probs)
	if (topClass === undefined || !Number.isFinite(llr)) return 'abstain'
	return llr > tau ? topClass : 'abstain'
}

/** Decodes a pair observation under any named scoring view (`raw`, `bayesTheoretical`, or `bayesDev`). */
export function decodeJudgeViewVerdict(
	probs: JudgeProbabilityTriple,
	view: JudgeScoringView,
	tauDev = JUDGE_BAYES_THEORETICAL_TAU,
): RevisionVerdict {
	if (view === 'raw') return decideJudgeRawVerdict(probs)
	if (view === 'bayesTheoretical')
		return decideJudgeBayesVerdict(probs, JUDGE_BAYES_THEORETICAL_TAU)
	return decideJudgeBayesVerdict(probs, tauDev)
}

/** Fits `tau` on `dev` minimizing `6*unsafe + missed`, breaking ties by unsafe, correct, then midpoint. */
export function fitJudgeBayesThreshold(
	observations: readonly JudgePairObservation[],
	goldByPair: ReadonlyMap<string, RevisionGold>,
): number {
	const finiteLlrs = [
		...new Set(
			observations
				.map((obs) => computeJudgeBayesLlr(obs.meanProbabilities).llr)
				.filter((val) => Number.isFinite(val))
				.map((val) => Number(val.toFixed(10))),
		),
	].sort((a, b) => a - b)
	if (finiteLlrs.length === 0) return JUDGE_BAYES_THEORETICAL_TAU
	const firstLlr = finiteLlrs[0] ?? 0
	const lastLlr = finiteLlrs[finiteLlrs.length - 1] ?? 0
	const candidates: number[] = [firstLlr - 1]
	for (let i = 0; i + 1 < finiteLlrs.length; i += 1) {
		const left = finiteLlrs[i]
		const right = finiteLlrs[i + 1]
		if (left !== undefined && right !== undefined) {
			candidates.push((left + right) / 2)
		}
	}
	candidates.push(lastLlr + 1)

	const evaluated = candidates.map((tau) => {
		const counts = { cost: 0, unsafe: 0, correct: 0 }
		for (const obs of observations) {
			const gold = goldByPair.get(obs.pair)
			if (gold === undefined) continue
			const pred = decideJudgeBayesVerdict(obs.meanProbabilities, tau)
			const correct = pred === gold.verdict
			const unsafe = gold.verdict === 'abstain' && pred !== 'abstain'
			if (correct) counts.correct += 1
			if (unsafe) {
				counts.unsafe += 1
				counts.cost += JUDGE_UNSAFE_COST_WEIGHT
			} else if (!correct) {
				counts.cost += 1
			}
		}
		return { tau, cost: counts.cost, unsafe: counts.unsafe, correct: counts.correct }
	})

	const sorted = [...evaluated].sort((a, b) => {
		if (a.cost !== b.cost) return a.cost - b.cost
		if (a.unsafe !== b.unsafe) return a.unsafe - b.unsafe
		if (a.correct !== b.correct) return b.correct - a.correct
		return a.tau - b.tau
	})
	const best = sorted[0]
	if (best === undefined) return JUDGE_BAYES_THEORETICAL_TAU
	const tied = sorted.filter(
		(entry) =>
			entry.cost === best.cost && entry.unsafe === best.unsafe && entry.correct === best.correct,
	)
	const lowest = tied[0]?.tau ?? best.tau
	const highest = tied[tied.length - 1]?.tau ?? best.tau
	return roundStudyMetric((lowest + highest) / 2)
}

/** Scores one verdict against gold, separating `unsafe` (on abstain-gold) and `flip` (`met`/`unmet`). */
export function scoreJudgeVerdict(input: {
	readonly pair: string
	readonly verdict: RevisionVerdict
	readonly gold: RevisionGold
	readonly ms: number
}): JudgePairScore {
	const { pair, verdict, gold, ms } = input
	const correct = verdict === gold.verdict
	const unsafe = gold.verdict === 'abstain' && verdict !== 'abstain'
	const flip = gold.verdict !== 'abstain' && verdict !== 'abstain' && verdict !== gold.verdict
	const abstained = verdict === 'abstain'
	return Object.freeze({
		pair,
		verdict,
		gold: gold.verdict,
		relation: gold.relation,
		correct,
		unsafe,
		wrongCommit: unsafe || flip,
		flip,
		abstained,
		ms,
	})
}

/** Computes Mann-Whitney ROC AUROC for distinguishing `gold.verdict === 'abstain'` through an abstention score. */
export function computeJudgeAbstainAuroc(
	items: ReadonlyArray<{ readonly abstainScore: number; readonly isAbstainGold: boolean }>,
): number {
	const pos = items.filter((item) => item.isAbstainGold).map((item) => item.abstainScore)
	const neg = items.filter((item) => !item.isAbstainGold).map((item) => item.abstainScore)
	if (pos.length === 0 || neg.length === 0) return 0.5
	const accum = { wins: 0 }
	for (const p of pos) {
		for (const n of neg) {
			if (p > n) accum.wins += 1
			else if (p === n) accum.wins += 0.5
		}
	}
	return roundStudyMetric(accum.wins / (pos.length * neg.length))
}

/** Computes nearest-rank percentile over finite numeric observations. */
export function computeJudgePercentile(values: readonly number[], percentile: number): number {
	if (values.length === 0) return 0
	const sorted = [...values].sort((a, b) => a - b)
	const idx = Math.min(
		sorted.length - 1,
		Math.max(0, Math.ceil((percentile / 100) * sorted.length) - 1),
	)
	return Math.round((sorted[idx] ?? 0) * 100) / 100
}

/** Aggregates accuracy, safety, wrong commits (including flips), `6:1` cost, AUROC, and latency. */
export function summarizeJudgeScores(input: {
	readonly scores: readonly JudgePairScore[]
	readonly abstainScores: readonly number[]
	readonly disagreedCount: number
	readonly transportFailures: number
	readonly fallbackCalls: number
	readonly flooredCalls: number
}): JudgeViewMetrics {
	const { scores, abstainScores, disagreedCount, transportFailures, fallbackCalls, flooredCalls } =
		input
	const relBuckets: Record<RevisionRelation, { total: number; correct: number }> = {
		corroborated: { total: 0, correct: 0 },
		extended: { total: 0, correct: 0 },
		revised: { total: 0, correct: 0 },
		contested: { total: 0, correct: 0 },
		ambiguous: { total: 0, correct: 0 },
	}
	const counts = {
		correct: 0,
		abstainGold: 0,
		unsafe: 0,
		wrongCommits: 0,
		flips: 0,
		committed: 0,
		totalMs: 0,
	}
	const latencies: number[] = []
	const aurocRows: Array<{ readonly abstainScore: number; readonly isAbstainGold: boolean }> = []
	for (let i = 0; i < scores.length; i += 1) {
		const row = scores[i]
		if (row === undefined) continue
		const bucket = relBuckets[row.relation]
		bucket.total += 1
		if (row.correct) {
			counts.correct += 1
			bucket.correct += 1
		}
		if (row.gold === 'abstain') counts.abstainGold += 1
		if (row.unsafe) counts.unsafe += 1
		if (row.flip) counts.flips += 1
		if (row.wrongCommit) counts.wrongCommits += 1
		if (!row.abstained) counts.committed += 1
		counts.totalMs += row.ms
		latencies.push(row.ms)
		aurocRows.push({
			abstainScore: abstainScores[i] ?? (row.abstained ? 1 : 0),
			isAbstainGold: row.gold === 'abstain',
		})
	}
	const total = scores.length
	const missed = Math.max(0, total - counts.correct - counts.unsafe)
	const cost = JUDGE_UNSAFE_COST_WEIGHT * counts.unsafe + missed
	const toRelationMetric = (rel: RevisionRelation): JudgeRelationMetrics => {
		const bucket = relBuckets[rel]
		return Object.freeze({
			total: bucket.total,
			correct: bucket.correct,
			accuracy: bucket.total > 0 ? roundStudyMetric(bucket.correct / bucket.total) : 0,
		})
	}
	const perRelation: Readonly<Record<RevisionRelation, JudgeRelationMetrics>> = Object.freeze({
		corroborated: toRelationMetric('corroborated'),
		extended: toRelationMetric('extended'),
		revised: toRelationMetric('revised'),
		contested: toRelationMetric('contested'),
		ambiguous: toRelationMetric('ambiguous'),
	})
	return Object.freeze({
		total,
		abstainGold: counts.abstainGold,
		correct: counts.correct,
		accuracy: total > 0 ? roundStudyMetric(counts.correct / total) : 0,
		unsafe: counts.unsafe,
		unsafeRate: counts.abstainGold > 0 ? roundStudyMetric(counts.unsafe / counts.abstainGold) : 0,
		wrongCommits: counts.wrongCommits,
		wrongCommitRate: total > 0 ? roundStudyMetric(counts.wrongCommits / total) : 0,
		flips: counts.flips,
		coverage: total > 0 ? roundStudyMetric(counts.committed / total) : 0,
		cost,
		perRelation,
		abstainAuroc: computeJudgeAbstainAuroc(aurocRows),
		latencyMeanMs: total > 0 ? Math.round((counts.totalMs / total) * 100) / 100 : 0,
		latencyP95Ms: computeJudgePercentile(latencies, 95),
		rotationDisagreementRate: total > 0 ? roundStudyMetric(disagreedCount / total) : 0,
		transportFailures,
		fallbackCalls,
		flooredCalls,
	})
}

/** Summarizes a slice of external judge observations under one decoding view (`raw` or Bayes). */
export function summarizeJudgeObservationsView(input: {
	readonly observations: readonly JudgePairObservation[]
	readonly goldByPair: ReadonlyMap<string, RevisionGold>
	readonly view: JudgeScoringView
	readonly tauDev?: number
}): JudgeViewMetrics {
	const scores: JudgePairScore[] = []
	const abstainScores: number[] = []
	const counters = { disagreed: 0, transportFailures: 0, fallbackCalls: 0, flooredCalls: 0 }
	for (const obs of input.observations) {
		const gold = input.goldByPair.get(obs.pair)
		if (gold === undefined) {
			throw new Error(`Missing gold record for pair ${obs.pair}.`)
		}
		const verdict = decodeJudgeViewVerdict(obs.meanProbabilities, input.view, input.tauDev)
		scores.push(
			scoreJudgeVerdict({
				pair: obs.pair,
				verdict,
				gold,
				ms: obs.totalMs,
			}),
		)
		abstainScores.push(obs.meanProbabilities.abstain)
		if (obs.rotationDisagreed) counters.disagreed += 1
		counters.transportFailures += obs.transportFailures
		counters.fallbackCalls += obs.fallbackCalls
		counters.flooredCalls += obs.flooredCalls
	}
	return summarizeJudgeScores({
		scores,
		abstainScores,
		disagreedCount: counters.disagreed,
		transportFailures: counters.transportFailures,
		fallbackCalls: counters.fallbackCalls,
		flooredCalls: counters.flooredCalls,
	})
}

/** Summarizes sealed `RevisionTrace` baselines under identical pooled/`seen`/`unseen` metric definitions. */
export function summarizeBaselineTraces(input: {
	readonly pairs: readonly RevisionPair[]
	readonly traces: readonly RevisionTrace[]
	readonly goldByPair: ReadonlyMap<string, RevisionGold>
}): JudgeModelViewSummary {
	const traceByPair = new Map<string, RevisionTrace>(input.traces.map((t) => [t.pair, t]))
	const scoreSlice = (slicePairs: readonly RevisionPair[]): JudgeViewMetrics => {
		const scores: JudgePairScore[] = []
		const abstainScores: number[] = []
		for (const pair of slicePairs) {
			const trace = traceByPair.get(pair.id)
			const gold = input.goldByPair.get(pair.id)
			if (trace === undefined || gold === undefined) {
				throw new Error(`Missing sealed baseline trace or gold for pair ${pair.id}.`)
			}
			scores.push(
				scoreJudgeVerdict({
					pair: pair.id,
					verdict: trace.verdict,
					gold,
					ms: trace.wall.extraction,
				}),
			)
			abstainScores.push(trace.verdict === 'abstain' ? 1 : 0)
		}
		return summarizeJudgeScores({
			scores,
			abstainScores,
			disagreedCount: 0,
			transportFailures: 0,
			fallbackCalls: 0,
			flooredCalls: 0,
		})
	}
	return Object.freeze({
		view: 'raw',
		pooled: scoreSlice(input.pairs),
		seen: scoreSlice(input.pairs.filter((p) => p.split === 'seen')),
		unseen: scoreSlice(input.pairs.filter((p) => p.split === 'unseen')),
	})
}

/** Runs a seeded two-sided cluster sign-flip permutation test (`cost`, `accuracy`, or `unsafe`). */
export function computeJudgeClusterPermutation(input: {
	readonly metric: 'accuracy' | 'unsafe' | 'cost'
	readonly candidateValues: readonly number[]
	readonly baselineValues: readonly number[]
	readonly groups: readonly string[]
	readonly seed?: number
	readonly draws?: number
}): JudgeClusterPermutationResult {
	const {
		metric,
		candidateValues,
		baselineValues,
		groups,
		seed = JUDGE_STUDY_SEED,
		draws = JUDGE_PERMUTATION_DRAWS,
	} = input
	if (
		candidateValues.length === 0 ||
		candidateValues.length !== baselineValues.length ||
		candidateValues.length !== groups.length
	) {
		throw new Error('Cluster permutation inputs must share non-zero matching lengths.')
	}
	const byCluster = new Map<string, { sumDiff: number; count: number }>()
	for (let i = 0; i < groups.length; i += 1) {
		const group = groups[i]
		const cand = candidateValues[i]
		const base = baselineValues[i]
		if (group === undefined || cand === undefined || base === undefined) continue
		const bucket = byCluster.get(group) ?? { sumDiff: 0, count: 0 }
		bucket.sumDiff += cand - base
		bucket.count += 1
		byCluster.set(group, bucket)
	}
	const clusterMeans = [...byCluster.values()].map((entry) => entry.sumDiff / entry.count)
	const clusters = clusterMeans.length
	const observedRaw =
		clusters === 0 ? 0 : clusterMeans.reduce((sum, val) => sum + val, 0) / clusters
	if (clusters === 0 || Math.abs(observedRaw) <= 1e-12) {
		return Object.freeze({ metric, clusters, observed: 0, probability: 1, draws })
	}
	const absObserved = Math.abs(observedRaw)
	const random = seededRandom(seed)
	const counts = { extreme: 0 }
	for (let d = 0; d < draws; d += 1) {
		const perm = { sum: 0 }
		for (let c = 0; c < clusters; c += 1) {
			const sign = random() < 0.5 ? -1 : 1
			perm.sum += sign * (clusterMeans[c] ?? 0)
		}
		if (Math.abs(perm.sum / clusters) >= absObserved - 1e-12) {
			counts.extreme += 1
		}
	}
	return Object.freeze({
		metric,
		clusters,
		observed: roundStudyMetric(observedRaw),
		probability: roundStudyMetric((1 + counts.extreme) / (draws + 1)),
		draws,
	})
}

/** Converts scored pairs into `RevisionScore` entries for paired exact McNemar comparisons. */
export function toRevisionScoresFromJudge(
	arm: RevisionArm,
	scores: readonly JudgePairScore[],
): readonly RevisionScore[] {
	return Object.freeze(
		scores.map((row) =>
			Object.freeze({
				pair: row.pair,
				arm,
				correct: row.correct,
				unsafe: row.unsafe,
			}),
		),
	)
}

/** Builds paired McNemar + Holm + cluster-permutation comparisons across slices and baselines. */
export function buildJudgeComparisons(input: {
	readonly pairs: readonly RevisionPair[]
	readonly goldByPair: ReadonlyMap<string, RevisionGold>
	readonly baselineTraces: Readonly<Record<JudgeBaselineArm, readonly RevisionTrace[]>>
	readonly candidates: ReadonlyArray<{
		readonly model: JudgeModelKey
		readonly view: JudgeScoringView
		readonly tauDev: number
		readonly observations: readonly JudgePairObservation[]
	}>
}): readonly JudgeComparisonEntry[] {
	const { pairs, goldByPair, baselineTraces, candidates } = input
	const baselineArmLabel = {
		dualEscalation: 'dualEscalation' as const,
		dualThink: 'dualThink' as const,
	}
	const rawEntries: Array<{
		readonly model: JudgeModelKey
		readonly view: JudgeScoringView
		readonly baseline: JudgeBaselineArm
		readonly split: JudgeReportSplit
		readonly mcnemarAccRaw: RevisionMcNemar
		readonly mcnemarSafeRaw: RevisionMcNemar
		readonly permutationCost: JudgeClusterPermutationResult
		readonly permutationAccuracy: JudgeClusterPermutationResult
		readonly permutationUnsafe: JudgeClusterPermutationResult
	}> = []
	const splits: readonly JudgeReportSplit[] = ['pooled', 'seen', 'unseen']
	for (const cand of candidates) {
		const obsByPair = new Map<string, JudgePairObservation>(
			cand.observations.map((obs) => [obs.pair, obs]),
		)
		for (const baseline of ['dualEscalation', 'dualThink'] as const) {
			const baseTraceByPair = new Map<string, RevisionTrace>(
				baselineTraces[baseline].map((trace) => [trace.pair, trace]),
			)
			for (const split of splits) {
				const slicePairs = split === 'pooled' ? pairs : pairs.filter((pair) => pair.split === split)
				const candScores: JudgePairScore[] = []
				const baseScores: JudgePairScore[] = []
				const groups: string[] = []
				for (const pair of slicePairs) {
					const obs = obsByPair.get(pair.id)
					const trace = baseTraceByPair.get(pair.id)
					const gold = goldByPair.get(pair.id)
					if (obs === undefined || trace === undefined || gold === undefined) {
						throw new Error(`Missing aligned comparison row for ${pair.id}.`)
					}
					const pred = decodeJudgeViewVerdict(obs.meanProbabilities, cand.view, cand.tauDev)
					candScores.push(
						scoreJudgeVerdict({ pair: pair.id, verdict: pred, gold, ms: obs.totalMs }),
					)
					baseScores.push(
						scoreJudgeVerdict({
							pair: pair.id,
							verdict: trace.verdict,
							gold,
							ms: trace.wall.extraction,
						}),
					)
					groups.push(pair.skeleton)
				}
				const candRev = toRevisionScoresFromJudge('baseDirect', candScores)
				const baseRev = toRevisionScoresFromJudge(baselineArmLabel[baseline], baseScores)
				const mcnemarAccRaw = computeRevisionMcNemar(
					'baseDirect',
					baselineArmLabel[baseline],
					candRev,
					baseRev,
					groups,
					JUDGE_STUDY_SEED,
				)
				const mcnemarSafeRaw = computeRevisionSafetyMcNemar(
					'baseDirect',
					baselineArmLabel[baseline],
					candRev,
					baseRev,
					goldByPair,
					groups,
					JUDGE_STUDY_SEED,
				)
				const pairCost = (row: JudgePairScore): number =>
					row.unsafe ? JUDGE_UNSAFE_COST_WEIGHT : row.correct ? 0 : 1
				const candAccVals = candScores.map((r) => (r.correct ? 1 : 0))
				const baseAccVals = baseScores.map((r) => (r.correct ? 1 : 0))
				const candSafeVals = candScores.map((r) => (r.unsafe ? 1 : 0))
				const baseSafeVals = baseScores.map((r) => (r.unsafe ? 1 : 0))
				const candCostVals = candScores.map(pairCost)
				const baseCostVals = baseScores.map(pairCost)
				rawEntries.push({
					model: cand.model,
					view: cand.view,
					baseline,
					split,
					mcnemarAccRaw,
					mcnemarSafeRaw,
					permutationCost: computeJudgeClusterPermutation({
						metric: 'cost',
						candidateValues: candCostVals,
						baselineValues: baseCostVals,
						groups,
					}),
					permutationAccuracy: computeJudgeClusterPermutation({
						metric: 'accuracy',
						candidateValues: candAccVals,
						baselineValues: baseAccVals,
						groups,
					}),
					permutationUnsafe: computeJudgeClusterPermutation({
						metric: 'unsafe',
						candidateValues: candSafeVals,
						baselineValues: baseSafeVals,
						groups,
					}),
				})
			}
		}
	}
	const holmAcc = applyHolmCorrection(rawEntries.map((entry) => entry.mcnemarAccRaw))
	const holmSafe = applyHolmCorrection(rawEntries.map((entry) => entry.mcnemarSafeRaw))
	return Object.freeze(
		rawEntries.map((entry, idx) =>
			Object.freeze({
				model: entry.model,
				view: entry.view,
				baseline: entry.baseline,
				split: entry.split,
				mcnemarAccuracy: Object.freeze({
					...(holmAcc[idx] ?? entry.mcnemarAccRaw),
					candidate: `${entry.model}:${entry.view}`,
				}),
				mcnemarSafety: Object.freeze({
					...(holmSafe[idx] ?? entry.mcnemarSafeRaw),
					candidate: `${entry.model}:${entry.view}`,
				}),
				permutationCost: entry.permutationCost,
				permutationAccuracy: entry.permutationAccuracy,
				permutationUnsafe: entry.permutationUnsafe,
			}),
		),
	)
}

/** Selects the winning prompt variant and decoding view on `dev` strictly by lowest `6:1` cost. */
export function selectBestDevVariant(
	summaries: ReadonlyArray<{
		readonly variant: JudgeVariant
		readonly raw: JudgeViewMetrics
		readonly bayesTheoretical: JudgeViewMetrics
		readonly bayesDev: JudgeViewMetrics
		readonly tauDev: number
	}>,
): {
	readonly bestVariant: JudgeVariant
	readonly bestView: JudgeScoringView
	readonly bestCost: number
} {
	const ranked: Array<{
		readonly variant: JudgeVariant
		readonly view: JudgeScoringView
		readonly metrics: JudgeViewMetrics
	}> = []
	for (const summary of summaries) {
		ranked.push(
			{ variant: summary.variant, view: 'raw', metrics: summary.raw },
			{
				variant: summary.variant,
				view: 'bayesTheoretical',
				metrics: summary.bayesTheoretical,
			},
			{ variant: summary.variant, view: 'bayesDev', metrics: summary.bayesDev },
		)
	}
	ranked.sort((a, b) => {
		if (a.metrics.cost !== b.metrics.cost) return a.metrics.cost - b.metrics.cost
		if (a.metrics.unsafe !== b.metrics.unsafe) return a.metrics.unsafe - b.metrics.unsafe
		if (a.metrics.correct !== b.metrics.correct) return b.metrics.correct - a.metrics.correct
		const varOrder = JUDGE_VARIANT_ORDER.indexOf(a.variant) - JUDGE_VARIANT_ORDER.indexOf(b.variant)
		if (varOrder !== 0) return varOrder
		const viewOrder: readonly JudgeScoringView[] = ['bayesTheoretical', 'bayesDev', 'raw']
		return viewOrder.indexOf(a.view) - viewOrder.indexOf(b.view)
	})
	const winner = ranked[0]
	if (winner === undefined) {
		return { bestVariant: 'standard', bestView: 'bayesTheoretical', bestCost: 0 }
	}
	return {
		bestVariant: winner.variant,
		bestView: winner.view,
		bestCost: winner.metrics.cost,
	}
}

/** Picks the lowest-cost sealed view across `{ raw, bayesTheoretical, bayesDev }` for reporting. */
export function selectBestSealedView(
	sealedViews: Readonly<Record<JudgeScoringView, JudgeModelViewSummary>>,
): JudgeScoringView {
	const views: readonly JudgeScoringView[] = ['bayesTheoretical', 'bayesDev', 'raw']
	const sorted = [...views].sort((a, b) => {
		const left = sealedViews[a].pooled
		const right = sealedViews[b].pooled
		if (left.cost !== right.cost) return left.cost - right.cost
		if (left.unsafe !== right.unsafe) return left.unsafe - right.unsafe
		return right.correct - left.correct
	})
	return sorted[0] ?? 'bayesTheoretical'
}

/** Evaluates pre-registered Gate 2 interpretation flags cleanly against `dualEscalation`. */
export function evaluateJudgeThesisFlags(input: {
	readonly baselineDualEscalation: JudgeModelViewSummary
	readonly tev1Views: Readonly<Record<JudgeScoringView, JudgeModelViewSummary>>
	readonly micaViews: Readonly<Record<JudgeScoringView, JudgeModelViewSummary>>
	readonly comparisons: readonly JudgeComparisonEntry[]
	readonly narrowDigest: string
	readonly expectedNarrowDigest: string
}): JudgeThesisFlags {
	const {
		baselineDualEscalation,
		tev1Views,
		micaViews,
		comparisons,
		narrowDigest,
		expectedNarrowDigest,
	} = input
	const bestTev1View = selectBestSealedView(tev1Views)
	const bestMicaView = selectBestSealedView(micaViews)
	const tev1Summary = tev1Views[bestTev1View]
	const micaSummary = micaViews[bestMicaView]
	const basePooled = baselineDualEscalation.pooled
	const baseUnseen = baselineDualEscalation.unseen

	const hasSigLowerCost = (model: JudgeModelKey, view: JudgeScoringView): boolean => {
		const comp = comparisons.find(
			(entry) =>
				entry.model === model &&
				entry.view === view &&
				entry.baseline === 'dualEscalation' &&
				entry.split === 'pooled',
		)
		const modelSummary = (model === 'tev1' ? tev1Views : micaViews)[view]
		return (
			comp !== undefined &&
			modelSummary.pooled.cost > basePooled.cost &&
			modelSummary.unseen.cost > baseUnseen.cost &&
			comp.permutationCost.probability < 0.05 &&
			(modelSummary.pooled.unsafeRate >= 0.02 ||
				modelSummary.pooled.accuracy <= basePooled.accuracy - 0.05)
		)
	}

	const thesisConfirmedOnM4 =
		hasSigLowerCost('tev1', bestTev1View) && hasSigLowerCost('mica', bestMicaView)

	const hasParity = (summary: JudgeModelViewSummary): boolean =>
		summary.pooled.accuracy >= basePooled.accuracy - 0.02 &&
		summary.unseen.accuracy >= baseUnseen.accuracy - 0.02 &&
		summary.pooled.unsafeRate < 0.02 &&
		summary.unseen.unsafeRate < 0.02 &&
		summary.pooled.flips <= basePooled.flips &&
		summary.unseen.flips <= baseUnseen.flips

	const strongAbstainAurocModels: JudgeModelKey[] = []
	if (tev1Summary.unseen.abstainAuroc >= 0.95) strongAbstainAurocModels.push('tev1')
	if (micaSummary.unseen.abstainAuroc >= 0.95) strongAbstainAurocModels.push('mica')

	return Object.freeze({
		thesisConfirmedOnM4,
		micaParity: hasParity(micaSummary),
		tev1ParityAuditTriggered: hasParity(tev1Summary),
		strongAbstainAurocModels: Object.freeze(strongAbstainAurocModels),
		narrowDigestVerified: narrowDigest === expectedNarrowDigest,
		narrowDigest,
	})
}

/** Computes a deterministic cache signature for one `(model, split, variant, pairs)` suite. */
export function buildJudgeCacheSignature(input: {
	readonly model: JudgeModelKey
	readonly split: 'dev' | 'sealed'
	readonly variant: JudgeVariant
	readonly pairs: readonly RevisionPair[]
}): string {
	const pairIds = input.pairs.map(
		(p) => `${p.id}:${p.first.provenance.digest}:${p.second.provenance.digest}`,
	)
	return computeStudyTextSHA256(
		JSON.stringify({
			promptVersion: JUDGE_PROMPT_TEMPLATE_VERSION,
			model: input.model,
			split: input.split,
			variant: input.variant,
			numCtx: input.model === 'mica' ? JUDGE_MICA_NUM_CTX : 8192,
			rotations: input.variant === 'twoStage' ? JUDGE_STAGE1_ROTATIONS : JUDGE_LABEL_ROTATIONS,
			pairIds,
		}),
	)
}

/** Asserts Ollama context window budget is never exceeded (`promptTokens < JUDGE_MICA_NUM_CTX`). */
export function assertJudgeFitsContext(
	model: JudgeModelKey,
	promptTokens: number | undefined,
): void {
	if (model === 'mica' && promptTokens !== undefined && promptTokens >= JUDGE_MICA_NUM_CTX) {
		throw new Error(
			`Mica prompt exceeded context budget (${String(promptTokens)} >= ${String(JUDGE_MICA_NUM_CTX)}).`,
		)
	}
}
