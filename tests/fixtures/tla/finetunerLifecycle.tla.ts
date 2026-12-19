// Traces: src/core/finetuners/Finetuner.ts:100-106
// Traces: src/core/finetuners/Finetuner.ts:138-153
// Traces: src/core/finetuners/Finetuner.ts:727-775
export interface FinetunerLifecycleState {
	a: 'idle' | 'snapshotting' | 'saved' | 'done'
	b: 'idle' | 'snapshotting' | 'saved' | 'done'
	step: 0 | 1
	snapStep: 0 | 1
	recordStep: 0 | 1
	emittedStep: 0 | 1
}

const state: FinetunerLifecycleState = {
	a: 'idle',
	b: 'idle',
	step: 0,
	snapStep: 0,
	recordStep: 0,
	emittedStep: 0,
}

export function startExecute(actor: 'a' | 'b'): void {
	if (actor === 'a') {
		if (state.a !== 'idle') return
		if (state.b === 'snapshotting' || state.b === 'saved') return
		state.a = 'snapshotting'
		state.snapStep = state.step
		return
	}
	if (state.b !== 'idle') return
	if (state.a === 'snapshotting' || state.a === 'saved') return
	state.b = 'snapshotting'
	state.snapStep = state.step
}

export function advanceStep(): void {
	if (state.step === 1) return
	state.step = 1
}

export function saveAndEmit(actor: 'a' | 'b'): void {
	if (actor === 'a' && state.a !== 'snapshotting') return
	if (actor === 'b' && state.b !== 'snapshotting') return
	state.recordStep = state.snapStep
	state.emittedStep = state.snapStep
	if (actor === 'a') {
		state.a = 'saved'
		return
	}
	state.b = 'saved'
}

export function finishExecute(actor: 'a' | 'b'): void {
	if (actor === 'a') {
		if (state.a !== 'saved') return
		state.a = 'done'
		return
	}
	if (state.b !== 'saved') return
	state.b = 'done'
}

export function atMostOneExecute(): boolean {
	const aBusy = state.a === 'snapshotting' || state.a === 'saved'
	const bBusy = state.b === 'snapshotting' || state.b === 'saved'
	return !(aBusy && bBusy)
}

export function checkpointStepConsistent(): boolean {
	return state.recordStep === state.emittedStep
}
