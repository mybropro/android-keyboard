package org.futo.voiceinput.shared.ggml

import ai.moonshine.voice.JNI
import ai.moonshine.voice.Transcriber
import kotlinx.coroutines.DelicateCoroutinesApi
import kotlinx.coroutines.newSingleThreadContext
import kotlinx.coroutines.withContext

@OptIn(DelicateCoroutinesApi::class)
private val moonshineInferenceContext = newSingleThreadContext("moonshine-inference")

/**
 * Moonshine v2 (English, Medium Streaming) speech-to-text via the official moonshine-voice SDK.
 *
 * Moonshine is single-model and English-only, so the whisper multi-model hints
 * (prompt/languages/bailLanguages/decodingMode/suppressNonSpeechTokens) are ignored and it never
 * throws [BailLanguageException]. It runs offline via [Transcriber.transcribeWithoutStreaming], so
 * no partial results are emitted.
 *
 * [modelDir] is an absolute filesystem path (e.g. a downloaded model under filesDir) holding the
 * Moonshine v2 streaming `.ort` files, `streaming_config.json`, and `tokenizer.bin`.
 */
class MoonshineRecognizer(
    modelDir: String,
    modelArch: Int = JNI.MOONSHINE_MODEL_ARCH_MEDIUM_STREAMING,
) : SpeechRecognizer {
    private val transcriber: Transcriber = Transcriber().apply {
        loadFromFiles(modelDir, modelArch)
    }

    override suspend fun infer(
        samples: FloatArray,
        prompt: String,
        languages: Array<String>,
        bailLanguages: Array<String>,
        decodingMode: DecodingMode,
        suppressNonSpeechTokens: Boolean,
        partialResultCallback: (String) -> Unit
    ): String = withContext(moonshineInferenceContext) {
        val transcript = transcriber.transcribeWithoutStreaming(samples, 16000)
        transcript?.lines
            ?.mapNotNull { it.text?.trim()?.takeIf { t -> t.isNotEmpty() } }
            ?.joinToString(" ")
            ?.trim()
            ?: ""
    }

    override fun cancel() {
        // transcribeWithoutStreaming is synchronous and not cancellable mid-inference; no-op.
    }

    override suspend fun close() = withContext(moonshineInferenceContext) {
        transcriber.close()
    }
}
