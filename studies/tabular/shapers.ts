import {
	arrayShape,
	integerShape,
	literalShape,
	nullableShape,
	objectShape,
	oneOfShape,
	optionalShape,
	stringShape,
} from '@orkestrel/contract'
import {
	TABULAR_COMMUTATIVES,
	TABULAR_DIGIT_LIMIT,
	TABULAR_DIVISIONS,
	TABULAR_ID_PATTERN,
	TABULAR_INTENTS,
	TABULAR_INTRINSICS,
	TABULAR_REASONS,
	TABULAR_RELATIONS,
	TABULAR_ROUNDINGS,
	TABULAR_SCALES,
	TABULAR_STEP_LIMIT,
} from './constants.ts'

/** Validates a step id. */
export const tabularIdShape = stringShape({ pattern: TABULAR_ID_PATTERN })

/** Validates a scale. */
export const tabularScaleShape = literalShape(TABULAR_SCALES)

/** Validates a cell pointer. */
export const tabularCellShape = objectShape({
	table: stringShape(),
	row: stringShape(),
	column: stringShape(),
})

/** Validates a cell operand. */
export const tabularCellOperandShape = objectShape({
	source: literalShape(['cell']),
	cell: tabularCellShape,
	quote: stringShape({ min: 1 }),
	period: nullableShape(stringShape()),
	unit: stringShape(),
	scale: tabularScaleShape,
})

/** Validates a prose operand. */
export const tabularProseOperandShape = objectShape({
	source: literalShape(['prose']),
	passage: stringShape(),
	quote: stringShape({ min: 1 }),
	period: nullableShape(stringShape()),
	unit: stringShape(),
	scale: tabularScaleShape,
})

/** Validates a closed constant, one variant per value and purpose. */
export const tabularIntrinsicShape = oneOfShape(
	...TABULAR_INTRINSICS.map((entry) =>
		objectShape({
			source: literalShape(['intrinsic']),
			value: literalShape([entry.value]),
			purpose: literalShape([entry.purpose]),
		}),
	),
)

/** Validates one operand. */
export const tabularOperandShape = oneOfShape(
	tabularCellOperandShape,
	tabularProseOperandShape,
	objectShape({ source: literalShape(['step']), step: tabularIdShape }),
	objectShape({ source: literalShape(['question']), quote: stringShape({ min: 1 }) }),
	tabularIntrinsicShape,
)

/** Validates one step. */
export const tabularStepShape = oneOfShape(
	objectShape({
		id: tabularIdShape,
		op: literalShape(['minus']),
		from: tabularOperandShape,
		to: tabularOperandShape,
		relation: literalShape(TABULAR_RELATIONS),
		intent: literalShape(TABULAR_INTENTS),
	}),
	objectShape({
		id: tabularIdShape,
		op: literalShape(['percent_change']),
		from: tabularOperandShape,
		to: tabularOperandShape,
		relation: literalShape(TABULAR_RELATIONS),
		intent: literalShape(TABULAR_INTENTS),
	}),
	objectShape({
		id: tabularIdShape,
		op: literalShape(['divide']),
		numerator: tabularOperandShape,
		denominator: tabularOperandShape,
		relation: literalShape(TABULAR_DIVISIONS),
	}),
	objectShape({
		id: tabularIdShape,
		op: literalShape(TABULAR_COMMUTATIVES),
		operands: arrayShape(tabularOperandShape, { min: 2 }),
	}),
	objectShape({
		id: tabularIdShape,
		op: literalShape(['lookup']),
		value: oneOfShape(tabularCellOperandShape, tabularProseOperandShape),
	}),
)

/** Validates the structure of one `orkestrel.tabular-program/v1` program. */
export const tabularProgramShape = oneOfShape(
	objectShape({
		status: literalShape(['answer']),
		steps: arrayShape(tabularStepShape, { min: 1, max: TABULAR_STEP_LIMIT }),
		result: tabularIdShape,
		unit: stringShape(),
		scale: tabularScaleShape,
	}),
	objectShape({
		status: literalShape(['abstain']),
		reason: literalShape(TABULAR_REASONS),
		evidence: arrayShape(oneOfShape(tabularCellShape, objectShape({ passage: stringShape() }))),
	}),
)

/** Validates the structure of the sources a program is executed against. */
export const tabularItemShape = objectShape({
	question: stringShape({ min: 1 }),
	tables: arrayShape(
		objectShape({
			id: stringShape({ min: 1 }),
			period: optionalShape(stringShape()),
			unit: optionalShape(stringShape()),
			scale: optionalShape(tabularScaleShape),
			columns: arrayShape(
				objectShape({
					id: stringShape({ min: 1 }),
					measure: optionalShape(stringShape({ min: 1 })),
					total: optionalShape(stringShape({ min: 1 })),
					period: optionalShape(stringShape()),
					unit: optionalShape(stringShape()),
					scale: optionalShape(tabularScaleShape),
				}),
				{ min: 1 },
			),
			rows: arrayShape(
				objectShape({
					id: stringShape({ min: 1 }),
					measure: optionalShape(stringShape({ min: 1 })),
					total: optionalShape(stringShape({ min: 1 })),
					period: optionalShape(stringShape()),
					unit: optionalShape(stringShape()),
					scale: optionalShape(tabularScaleShape),
					cells: arrayShape(stringShape()),
				}),
			),
		}),
	),
	passages: arrayShape(
		objectShape({
			id: stringShape({ min: 1 }),
			text: stringShape(),
			period: optionalShape(stringShape()),
			unit: optionalShape(stringShape()),
			measure: optionalShape(stringShape({ min: 1 })),
		}),
	),
	periods: arrayShape(
		objectShape({
			label: stringShape({ min: 1 }),
			startDate: stringShape({ date: true }),
			endDate: stringShape({ date: true }),
		}),
	),
	precision: objectShape({
		digits: integerShape({ min: 0, max: TABULAR_DIGIT_LIMIT }),
		rounding: literalShape(TABULAR_ROUNDINGS),
	}),
})
