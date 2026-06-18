package org.futo.voiceinput.shared.ggml

import android.content.res.AssetManager
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineMoonshineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import kotlinx.coroutines.DelicateCoroutinesApi
import kotlinx.coroutines.newSingleThreadContext
import kotlinx.coroutines.withContext

@OptIn(DelicateCoroutinesApi::class)
private val moonshineInferenceContext = newSingleThreadContext("moonshine-inference")

/**
 * Moonshine (English) speech-to-text via the sherpa-onnx Kotlin API.
 *
 * Moonshine is single-model and English-only, so the whisper multi-model hints
 * (prompt/languages/bailLanguages/decodingMode/suppressNonSpeechTokens) are ignored and it never
 * throws [BailLanguageException]. It is a non-streaming/offline recognizer, so no partial results
 * are emitted.
 *
 * [modelDir] holds the model files (preprocess.onnx, encode.int8.onnx, uncached_decode.int8.onnx,
 * cached_decode.int8.onnx, tokens.txt). When [assetManager] is non-null, [modelDir] is an asset
 * path; when null, it is an absolute filesystem path (e.g. a downloaded model under filesDir).
 */
class MoonshineRecognizer(
    modelDir: String,
    assetManager: AssetManager?,
    numThreads: Int = 4
) : SpeechRecognizer {
    private val recognizer: OfflineRecognizer = OfflineRecognizer(
        assetManager = assetManager,
        config = OfflineRecognizerConfig(
            modelConfig = OfflineModelConfig(
                moonshine = OfflineMoonshineModelConfig(
                    preprocessor = "$modelDir/preprocess.onnx",
                    encoder = "$modelDir/encode.int8.onnx",
                    uncachedDecoder = "$modelDir/uncached_decode.int8.onnx",
                    cachedDecoder = "$modelDir/cached_decode.int8.onnx",
                ),
                tokens = "$modelDir/tokens.txt",
                numThreads = numThreads,
                provider = "cpu",
                modelType = "moonshine",
            ),
            decodingMethod = "greedy_search",
        )
    )

    override suspend fun infer(
        samples: FloatArray,
        prompt: String,
        languages: Array<String>,
        bailLanguages: Array<String>,
        decodingMode: DecodingMode,
        suppressNonSpeechTokens: Boolean,
        partialResultCallback: (String) -> Unit
    ): String = withContext(moonshineInferenceContext) {
        val stream = recognizer.createStream()
        try {
            stream.acceptWaveform(samples, sampleRate = 16000)
            recognizer.decode(stream)
            recognizer.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }

    override fun cancel() {
        // sherpa-onnx offline decode is synchronous and not cancellable mid-inference; no-op.
    }

    override suspend fun close() = withContext(moonshineInferenceContext) {
        recognizer.release()
    }
}
