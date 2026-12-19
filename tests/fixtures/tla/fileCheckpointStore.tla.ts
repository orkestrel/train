// Traces: src/server/stores/FileCheckpointStore.ts:73-82
// Traces: src/server/stores/FileCheckpointStore.ts:159-203
// Traces: src/server/stores/FileCheckpointStore.ts:206-235
export interface FileCheckpointStoreState {
	a: 'idle' | 'waiting' | 'running' | 'done'
	b: 'idle' | 'waiting' | 'running' | 'done'
}

const state: FileCheckpointStoreState = {
	a: 'idle',
	b: 'idle',
}

export function startMutation(actor: 'a' | 'b'): void {
	if (actor === 'a') {
		if (state.a !== 'idle') return
		state.a = state.b === 'running' ? 'waiting' : 'running'
		return
	}
	if (state.b !== 'idle') return
	state.b = state.a === 'running' ? 'waiting' : 'running'
}

export function enterCritical(actor: 'a' | 'b'): void {
	if (actor === 'a') {
		if (state.a !== 'waiting') return
		if (state.b === 'running') return
		state.a = 'running'
		return
	}
	if (state.b !== 'waiting') return
	if (state.a === 'running') return
	state.b = 'running'
}

export function finishMutation(actor: 'a' | 'b'): void {
	if (actor === 'a') {
		if (state.a !== 'running') return
		state.a = 'done'
		return
	}
	if (state.b !== 'running') return
	state.b = 'done'
}

export function atMostOneWriter(): boolean {
	return !(state.a === 'running' && state.b === 'running')
}
