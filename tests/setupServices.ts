// Verifies that the dedicated Ollama executable (`STUDY_OLLAMA`) and the sibling `../learn`
// reference GGUF files exist before any live-service proof runs. Throws loudly when any prerequisite
// is absent.
import { existsSync } from 'node:fs'
import { OLLAMA_QWEN35_PATH, OLLAMA_SMOLLM2_PATH, resolveOllamaExecutable } from './setupOllama.js'

resolveOllamaExecutable()

for (const modelPath of [OLLAMA_SMOLLM2_PATH, OLLAMA_QWEN35_PATH]) {
	if (!existsSync(modelPath)) {
		throw new Error(`Missing required reference GGUF file for live Ollama proof: ${modelPath}`)
	}
}
