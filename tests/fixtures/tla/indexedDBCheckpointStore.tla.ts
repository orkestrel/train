// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:88-99
// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:173-187
// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:190-222
export interface IndexedDBCheckpointStoreState {
	tx: 'idle' | 'open' | 'committed' | 'aborted'
	signal: 'live' | 'aborted'
	actionDone: boolean
	committedAfterAbort: boolean
}

const state: IndexedDBCheckpointStoreState = {
	tx: 'idle',
	signal: 'live',
	actionDone: false,
	committedAfterAbort: false,
}

export function openWrite(): void {
	if (state.tx !== 'idle') return
	if (state.signal === 'aborted') return
	state.tx = 'open'
	state.actionDone = false
}

export function completeAction(): void {
	if (state.tx !== 'open') return
	if (state.actionDone) return
	state.actionDone = true
}

export function fireAbort(): void {
	if (state.signal === 'aborted') return
	state.signal = 'aborted'
	if (state.tx === 'open') {
		state.tx = 'aborted'
	}
}

export function commitWrite(): void {
	if (state.tx !== 'open') return
	if (!state.actionDone) return
	if (state.signal === 'aborted') {
		state.committedAfterAbort = true
	}
	state.tx = 'committed'
}

export function noCommitAfterAbort(): boolean {
	return !state.committedAfterAbort
}
