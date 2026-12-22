import { createContract } from '@orkestrel/contract'
import { tabularItemShape, tabularProgramShape } from './shapers.ts'

/** Publishes the structural contract of a program. Its `schema` constrains decoding. */
export const TABULAR_PROGRAM_CONTRACT = createContract(tabularProgramShape)

/** Publishes the structural contract of an item. */
export const TABULAR_ITEM_CONTRACT = createContract(tabularItemShape)
