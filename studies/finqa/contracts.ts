import { createContract } from '@orkestrel/contract'
import { finqaProgramRecordShape, finqaRawRecordShape } from './shapers.ts'

/** Publishes the `@orkestrel/contract` admission validator for raw FinQA records. */
export const finqaRawRecordContract = createContract(finqaRawRecordShape)

/** Publishes the `@orkestrel/contract` admission validator for program-first L2 FinQA records. */
export const finqaProgramRecordContract = createContract(finqaProgramRecordShape)
