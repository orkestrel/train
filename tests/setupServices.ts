// Verifies that the dedicated Ollama executable (`STUDY_OLLAMA`) and the sibling `../infer`
// reference GGUF files exist before any live-service proof runs. Throws loudly when any prerequisite
// is absent.
import {
	resolveOllamaExecutable,
	resolveOllamaQwen35Path,
	resolveOllamaSmolLM2Path,
} from './setupOllama.js'

resolveOllamaExecutable()
resolveOllamaSmolLM2Path()
resolveOllamaQwen35Path()
