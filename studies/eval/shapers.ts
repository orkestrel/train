import {
	arrayShape,
	booleanShape,
	integerShape,
	literalShape,
	nullableShape,
	numberShape,
	objectShape,
	optionalShape,
	recordShape,
	stringShape,
	unionShape,
} from '@orkestrel/contract'
import { SHA256_PATTERN } from '@orkestrel/infer'
import {
	CARD_BUCKETS,
	CARD_CALIBRATION_ROWS,
	CARD_CATEGORIES,
	CARD_CONTEXTS,
	CARD_CURVE_POINTS,
	CARD_DOMAIN_WINDOWS,
	CARD_DOMAINS,
	CARD_FORMATS,
	CARD_HEADS,
	CARD_LABEL_LIMIT,
	CARD_LOOKS,
	CARD_MODES,
	CARD_PERTURBATIONS,
	CARD_Q4_ROWS,
	CARD_ROLES,
	CARD_SCHEMA,
	CARD_SUPPRESSED,
	CARD_VOCABULARIES,
	DEV_READ_LIMIT,
} from './constants.ts'

/** Validates a lowercase SHA-256 digest. */
export const cardDigestShape = stringShape({ pattern: SHA256_PATTERN })

/** Validates a bounded, non-empty label. */
export const cardLabelShape = stringShape({ min: 1, max: CARD_LABEL_LIMIT })

/** Validates a non-negative count. */
export const cardCountShape = integerShape({ min: 0 })

/** Validates a non-negative measure. */
export const cardMeasureShape = numberShape({ min: 0 })

/** Validates a share or probability from `0` to `1`. */
export const cardShareShape = numberShape({ min: 0, max: 1 })

/** Validates the withheld-cell marker. */
export const cardSuppressedShape = literalShape([CARD_SUPPRESSED])

/** Validates a count that can be withheld. */
export const cardCellShape = unionShape(cardCountShape, cardSuppressedShape)

/** Validates the evaluated artifact. */
export const cardArtifactShape = objectShape({
	name: cardLabelShape,
	category: literalShape(CARD_CATEGORIES),
	parameters: integerShape({ min: 1 }),
	format: literalShape(CARD_FORMATS),
	tiedHeadFormat: literalShape(CARD_HEADS),
	vocabularySize: literalShape(CARD_VOCABULARIES),
	contextLimit: integerShape({ min: 1 }),
	digest: cardDigestShape,
	base: optionalShape(cardDigestShape),
	tokenizer: cardLabelShape,
	activeAdapters: arrayShape(cardDigestShape),
})

/** Validates training provenance. */
export const cardLineageShape = objectShape({
	parent: nullableShape(cardLabelShape),
	lake: cardLabelShape,
	vault: cardLabelShape,
	feed: cardLabelShape,
	wheel: cardLabelShape,
	tokens: cardCountShape,
	units: cardMeasureShape,
	generalReplayShare: cardShareShape,
	maxCumulativeExposure: cardMeasureShape,
	finalTrainLossNats: cardMeasureShape,
})

/** Validates one decoding arm. */
export const cardArmShape = objectShape({
	total: integerShape({ min: 1 }),
	exact: cardCellShape,
	wilson: unionShape(
		objectShape({ lower: cardShareShape, upper: cardShareShape }),
		cardSuppressedShape,
	),
	valid: cardCellShape,
	unsafe: objectShape({
		emitted: cardCellShape,
		constrained: cardCellShape,
		committed: cardCountShape,
	}),
	refused: cardCellShape,
	credited: literalShape([0]),
})

/** Validates failure counts by bucket and tag. */
export const cardFailuresShape = objectShape({
	buckets: objectShape({
		invalid_output: cardCellShape,
		positional_operands: cardCellShape,
		ungrounded_constant: cardCellShape,
		wrong_cell: cardCellShape,
		wrong_period: cardCellShape,
		unit_or_scale: cardCellShape,
		wrong_operator: cardCellShape,
		reversed_operands: cardCellShape,
		wrong_intent: cardCellShape,
		missed_abstain: cardCellShape,
		false_abstain: cardCellShape,
		other: cardCellShape,
	}),
	tags: objectShape({
		signFlip: cardCellShape,
		cueAbsorption: cardCellShape,
		scopeViolation: cardCellShape,
		hallucinatedApi: cardCellShape,
		nodeBoundaryLeak: cardCellShape,
	}),
})

/** Validates one suite. */
export const cardSuiteShape = objectShape({
	name: cardLabelShape,
	digest: cardDigestShape,
	grader: cardLabelShape,
	role: literalShape(CARD_ROLES),
	raw: cardArmShape,
	masked: cardArmShape,
	dependency: nullableShape(unionShape(numberShape({ max: 1 }), cardSuppressedShape)),
	failures: cardFailuresShape,
})

/** Validates paired counts. */
export const cardFlipsShape = objectShape({
	fixed: cardCountShape,
	broken: cardCountShape,
	unchanged: cardCountShape,
})

/** Validates paired counts with their McNemar probability. */
export const cardPairedShape = objectShape({
	fixed: cardCountShape,
	broken: cardCountShape,
	unchanged: cardCountShape,
	p: cardShareShape,
})

/** Validates one comparison with a baseline. */
export const cardTransitionShape = objectShape({
	suite: cardLabelShape,
	against: cardDigestShape,
	overall: objectShape({
		fixed: cardCellShape,
		broken: cardCellShape,
		unchanged: cardCellShape,
		p: unionShape(cardShareShape, cardSuppressedShape),
	}),
	buckets: optionalShape(
		objectShape({
			invalid_output: cardFlipsShape,
			positional_operands: cardFlipsShape,
			ungrounded_constant: cardFlipsShape,
			wrong_cell: cardFlipsShape,
			wrong_period: cardFlipsShape,
			unit_or_scale: cardFlipsShape,
			wrong_operator: cardFlipsShape,
			reversed_operands: cardFlipsShape,
			wrong_intent: cardFlipsShape,
			missed_abstain: cardFlipsShape,
			false_abstain: cardFlipsShape,
			other: cardFlipsShape,
		}),
	),
	bucketShifts: optionalShape(
		arrayShape(
			objectShape({
				from: literalShape(CARD_BUCKETS),
				to: literalShape(CARD_BUCKETS),
				count: integerShape({ min: 1 }),
			}),
		),
	),
})

/** Validates calibration quality. */
export const cardCalibrationShape = objectShape({
	rows: integerShape({ min: CARD_CALIBRATION_ROWS }),
	brier: unionShape(numberShape({ min: 0, max: 2 }), cardSuppressedShape),
	ece: unionShape(cardShareShape, cardSuppressedShape),
	aurc: unionShape(cardShareShape, cardSuppressedShape),
	curve: unionShape(
		arrayShape(objectShape({ coverage: cardShareShape, risk: cardShareShape }), {
			min: CARD_CURVE_POINTS,
		}),
		cardSuppressedShape,
	),
	abstain: objectShape({
		precision: unionShape(cardShareShape, cardSuppressedShape),
		recall: unionShape(cardShareShape, cardSuppressedShape),
		f1: unionShape(cardShareShape, cardSuppressedShape),
		falseAbstain: cardCellShape,
		missedAbstain: cardCellShape,
	}),
})

/** Validates one forgetting entry. */
export const cardForgettingShape = unionShape(
	objectShape({
		domain: literalShape(CARD_DOMAINS),
		windows: integerShape({ min: CARD_DOMAIN_WINDOWS }),
		positions: integerShape({ min: 1 }),
		before: numberShape({ over: 0 }),
		after: numberShape({ over: 0 }),
	}),
	objectShape({
		domain: literalShape(['core']),
		delta: numberShape({ min: -100, max: 100 }),
	}),
)

/** Validates the quantization comparison. */
export const cardQuantizationShape = objectShape({
	reference: literalShape(CARD_FORMATS),
	shippedFormat: literalShape(CARD_FORMATS),
	rows: integerShape({ min: CARD_Q4_ROWS }),
	tasks: cardPairedShape,
	signs: cardCountShape,
	unsafe: cardCountShape,
	divergence: cardMeasureShape,
	logit: cardMeasureShape,
	match: cardShareShape,
	prose: numberShape(),
})

/** Validates one perturbation. */
export const cardPerturbationShape = objectShape({
	name: literalShape(CARD_PERTURBATIONS),
	rows: cardCountShape,
	consistent: cardCountShape,
	exact: cardPairedShape,
	unsafe: cardCountShape,
})

/** Validates one runtime measurement. */
export const cardRuntimeShape = objectShape({
	device: cardLabelShape,
	context: literalShape(CARD_CONTEXTS),
	adapters: cardCountShape,
	vramMiB: cardMeasureShape,
	tabRamMiB: cardMeasureShape,
	tabPlusVramMiB: cardMeasureShape,
	gpuProcessRamMiB: cardMeasureShape,
	gpuProcessRamDeltaMiB: numberShape(),
	wasmHeapMiB: cardMeasureShape,
	cpuOffloadBytes: literalShape([0]),
	prefill: cardMeasureShape,
	decode: cardMeasureShape,
	p50: cardMeasureShape,
	p95: cardMeasureShape,
	fast: cardMeasureShape,
	escalated: cardMeasureShape,
})

/** Validates evaluation governance. */
export const cardGovernanceShape = objectShape({
	reads: recordShape(integerShape({ min: 0, max: DEV_READ_LIMIT })),
	selectionBiasPenaltyPp: cardMeasureShape,
	looks: literalShape(CARD_LOOKS),
	thresholds: cardDigestShape,
	approver: nullableShape(cardLabelShape),
	locked: booleanShape(),
	leak: literalShape([false]),
})

/** Validates the structure of one `orkestrel.transparency-card/v1` card. */
export const transparencyCardShape = objectShape({
	schema: literalShape([CARD_SCHEMA]),
	cardSha256: cardDigestShape,
	generatedAt: stringShape({ min: 20, max: 40 }),
	rungId: cardLabelShape,
	parentRungId: nullableShape(cardLabelShape),
	evaluationMode: literalShape(CARD_MODES),
	artifact: cardArtifactShape,
	lineage: cardLineageShape,
	suites: arrayShape(cardSuiteShape, { min: 1 }),
	transitions: arrayShape(cardTransitionShape),
	calibration: cardCalibrationShape,
	forgetting: arrayShape(cardForgettingShape),
	quantization: cardQuantizationShape,
	perturbation: arrayShape(cardPerturbationShape),
	runtime: arrayShape(cardRuntimeShape, { min: 1 }),
	governance: cardGovernanceShape,
})

/** Validates one `dev-eval-ledger.ndjson` line. */
export const devReadShape = objectShape({
	id: cardLabelShape,
	time: stringShape({ min: 20, max: 40 }),
	suite: cardLabelShape,
	rung: cardLabelShape,
	digest: cardDigestShape,
	candidate: cardDigestShape,
	rows: integerShape({ min: 1 }),
})
