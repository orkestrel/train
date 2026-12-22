import type { TabularItem, TabularProgram } from './types.ts'
import { holds } from '@orkestrel/contract'
import { TABULAR_ITEM_CONTRACT, TABULAR_PROGRAM_CONTRACT } from './contracts.ts'
import { matchesItemPeriods, scanTabularGraph } from './helpers.ts'

/** Checks whether a value has the structure of a program, without checking its step graph. */
export function isTabularStructure(value: unknown): value is TabularProgram {
	return holds(() => TABULAR_PROGRAM_CONTRACT.is(value))
}

/** Checks whether a value is a program whose step graph is acyclic, ordered, and fully used. */
export function isTabularProgram(value: unknown): value is TabularProgram {
	return isTabularStructure(value) && scanTabularGraph(value) === undefined
}

/** Checks whether a value is an item with aligned cells, ordered dates, and declared periods. */
export function isTabularItem(value: unknown): value is TabularItem {
	return holds(() => TABULAR_ITEM_CONTRACT.is(value) && matchesItemPeriods(value))
}
