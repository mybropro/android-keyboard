package org.futo.voiceinput.shared.ggml

/**
 * A speech-to-text engine producing a transcript from 16 kHz mono float PCM.
 *
 * The voice-input pipeline ([org.futo.voiceinput.shared.whisper.MultiModelRunner],
 * [org.futo.voiceinput.shared.whisper.ModelManager]) depends only on this interface, so engines
 * are interchangeable per model. A [org.futo.voiceinput.shared.types.ModelLoader] decides which
 * implementation backs a given model (e.g. whisper.cpp vs. sherpa-onnx Moonshine).
 *
 * Implemented by [WhisperGGML] (whisper.cpp/ggml) and
 * [org.futo.voiceinput.shared.ggml.MoonshineRecognizer] (sherpa-onnx).
 */
interface SpeechRecognizer {
    /**
     * Transcribe [samples] (mono, 16 kHz, float PCM in [-1, 1]) to text.
     *
     * [prompt], [languages], [bailLanguages], [decodingMode] and [suppressNonSpeechTokens] are
     * whisper multi-model hints. Engines that don't support them (e.g. Moonshine, which is
     * English-only and single-model) ignore them and never throw [BailLanguageException].
     *
     * [partialResultCallback] may be invoked with intermediate transcripts; engines that don't
     * stream partials simply never call it.
     */
    @Throws(BailLanguageException::class, InferenceCancelledException::class)
    suspend fun infer(
        samples: FloatArray,
        prompt: String,
        languages: Array<String>,
        bailLanguages: Array<String>,
        decodingMode: DecodingMode,
        suppressNonSpeechTokens: Boolean,
        partialResultCallback: (String) -> Unit
    ): String

    /** Request cancellation of an in-progress [infer]. Best-effort; may be a no-op for some engines. */
    fun cancel()

    /** Release native resources. The instance must not be used afterwards. */
    suspend fun close()
}
