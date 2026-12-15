import type { FoundryErrorCode, FoundryErrorOptions } from './types.ts'
import { holds, INTRINSICS, isFunction, isInstance, isObject, literalOf } from '@orkestrel/contract'
import { FOUNDRY_ERROR_CODES } from './constants.ts'

const FOUNDRY_ERROR_BRAND = Symbol.for('@orkestrel/train.FoundryError')
const isFoundryErrorCode = literalOf(FOUNDRY_ERROR_CODES)

/**
 * Represents a structured refusal raised during Foundry corpus ingestion, lineage verification,
 * sealed-look enforcement, or chunk assembly.
 *
 * @example
 * ```ts
 * import { FoundryError, isFoundryError } from './index.ts'
 *
 * const error = new FoundryError('Digest mismatch.', { code: 'DIGEST' })
 * isFoundryError(error) // true
 * ```
 */
export class FoundryError extends Error {
	readonly code: FoundryErrorCode
	readonly context?: Readonly<Record<string, unknown>>

	/**
	 * Creates a branded `FoundryError` carrying a declared machine-readable code and optional metadata.
	 *
	 * @param message - Fixed human-readable description carried as `Error.message`
	 * @param options - Error options holding required `code` and optional `context` and `cause`
	 */
	constructor(message: string, options: FoundryErrorOptions) {
		super(message, options.cause === undefined ? undefined : { cause: options.cause })
		INTRINSICS.define(this, FOUNDRY_ERROR_BRAND, { value: this })
		this.name = 'FoundryError'
		this.code = options.code
		if (options.context !== undefined) {
			this.context = options.context
		}
	}
}

/**
 * Narrows an unknown caught value to a branded {@link FoundryError}.
 *
 * @param value - Unknown candidate value (typically a `catch` binding)
 * @returns True if `value` is a branded `FoundryError`; false otherwise
 *
 * @example
 * ```ts
 * isFoundryError(new FoundryError('Bad argument.', { code: 'ARGUMENT' })) // true
 * isFoundryError(new Error('Plain error')) // false
 * ```
 */
export function isFoundryError(value: unknown): value is FoundryError {
	return holds(() => {
		if (!isInstance(value, Error) || INTRINSICS.prototype(value) === Error.prototype) {
			return false
		}
		if (INTRINSICS.describe(value, FOUNDRY_ERROR_BRAND)?.value !== value) {
			return false
		}
		if (!isFoundryErrorCode(INTRINSICS.reflect.read(value, 'code'))) {
			return false
		}
		const context = INTRINSICS.reflect.read(value, 'context')
		return context === undefined || isObject(context) || isFunction(context)
	})
}
