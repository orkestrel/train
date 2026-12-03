/** Maps served static file extensions to HTTP Content-Type headers for study browser pages. */
export const STUDY_MIME_TYPES: Readonly<Record<string, string>> = Object.freeze({
	'.js': 'text/javascript; charset=utf-8',
	'.mjs': 'text/javascript; charset=utf-8',
	'.json': 'application/json; charset=utf-8',
	'.html': 'text/html; charset=utf-8',
	'.wasm': 'application/wasm',
})
