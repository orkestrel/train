/**
 * Holds the media type of a head file a page receives.
 *
 * @remarks
 * GGUF has no registered media type, so a head file is opaque bytes to the page.
 *
 * @example
 * ```ts
 * HEAD_FILE_TYPE // 'application/octet-stream'
 * ```
 */
export const HEAD_FILE_TYPE = 'application/octet-stream'
