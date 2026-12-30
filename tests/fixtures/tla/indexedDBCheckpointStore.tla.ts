// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:99-127
// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:207-214
// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:220-223
// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:226-258
// Traces: src/browser/stores/IndexedDBCheckpointStore.ts:261-269
export interface IndexedDBCheckpointStoreState {
	phase: 'place' | 'move' | 'settled'
	tx: 'idle' | 'open' | 'committed' | 'aborted'
	signal: 'live' | 'aborted'
	actionDone: boolean
	committedAfterAbort: boolean
	slot: 'empty' | 'own' | 'rival'
	claim: 'empty' | 'own' | 'rival'
	pointer: 'prior' | 'own'
}

const state: IndexedDBCheckpointStoreState = {
	phase: 'place',
	tx: 'idle',
	signal: 'live',
	actionDone: false,
	committedAfterAbort: false,
	slot: 'empty',
	claim: 'empty',
	pointer: 'prior',
}

export function openWrite(): void {
	if (state.phase === 'settled') return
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

export function exceedQuota(): void {
	if (state.tx !== 'open') return
	state.tx = 'aborted'
}

export function commitWrite(): void {
	if (state.tx !== 'open') return
	if (!state.actionDone) return
	if (state.signal === 'aborted') {
		state.committedAfterAbort = true
	}
	state.actionDone = false
	if (state.phase === 'place') {
		state.slot = 'own'
		state.claim = 'own'
		state.phase = 'move'
		state.tx = 'idle'
		return
	}
	if (state.claim !== 'own') {
		state.phase = 'place'
		state.tx = 'idle'
		return
	}
	state.pointer = 'own'
	state.claim = 'empty'
	state.phase = 'settled'
	state.tx = 'committed'
}

export function interleaveRival(actor: 'save' | 'remove'): void {
	if (state.phase === 'settled') return
	if (state.tx === 'open') return
	if (actor === 'save') {
		state.slot = 'rival'
		state.claim = 'rival'
		return
	}
	state.slot = 'empty'
	state.claim = 'empty'
}

export function noCommitAfterAbort(): boolean {
	return !state.committedAfterAbort
}

export function pointerNamesOwnBytes(): boolean {
	return state.pointer === 'prior' || state.slot === 'own'
}
