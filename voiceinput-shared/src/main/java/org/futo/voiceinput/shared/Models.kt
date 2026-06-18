package org.futo.voiceinput.shared

import org.futo.voiceinput.shared.types.ModelBuiltInAsset
import org.futo.voiceinput.shared.types.ModelDownloadable
import org.futo.voiceinput.shared.types.ModelLoader
import org.futo.voiceinput.shared.types.ModelMoonshineDownloadable
import org.futo.voiceinput.shared.types.MoonshineFile

// Moonshine (sherpa-onnx) is an OPT-IN alternative English voice model: ~2x faster than
// whisper-tiny on device with equal-or-better accuracy, but uses a different engine (sherpa-onnx
// instead of whisper.cpp). It is NOT the default — whisper tiny-en stays the default. The user
// enables it via the USE_MOONSHINE_ENGLISH setting; ResourceHelper.tryFindingVoiceInputModelForLocale
// then returns this loader for English, and the backend swaps automatically
// (ModelLoader.loadRecognizer returns a MoonshineRecognizer). Downloaded on first use.
private const val MOONSHINE_BASE_URL =
    "https://huggingface.co/csukuangfj/sherpa-onnx-moonshine-tiny-en-int8/resolve/main"

val MOONSHINE_ENGLISH_MODEL: ModelLoader = ModelMoonshineDownloadable(
    name = R.string.moonshine_en_name,
    dirName = "moonshine-tiny-en-int8",
    files = listOf(
        MoonshineFile("preprocess.onnx", "$MOONSHINE_BASE_URL/preprocess.onnx",
            "f33addce61a143460fe753b5ee5b7db255e5140b5b779c065b94f6c83ff0bf4e"),
        MoonshineFile("encode.int8.onnx", "$MOONSHINE_BASE_URL/encode.int8.onnx",
            "8774dfba578de027ec6595c2c654a0836434489bc963a0db124a7f181f571acb"),
        MoonshineFile("uncached_decode.int8.onnx", "$MOONSHINE_BASE_URL/uncached_decode.int8.onnx",
            "216737000dd5881a17aa043f6bbd286add33e4c3b0ae257153e2ec15438bdc41"),
        MoonshineFile("cached_decode.int8.onnx", "$MOONSHINE_BASE_URL/cached_decode.int8.onnx",
            "2aff28bba6a03d8dcf5c9feac45462629bae37317442299f28115ad09da773f6"),
        MoonshineFile("tokens.txt", "$MOONSHINE_BASE_URL/tokens.txt",
            "1165c2aeb9f72f457a83be2d459a09054f27490acd9b41bd43794dfd25e296ea"),
    )
)

// Default English model is unchanged: the built-in whisper tiny-en (whisper.cpp).
val BUILTIN_ENGLISH_MODEL: ModelLoader = ModelBuiltInAsset(
    name = R.string.tiny_en_name,
    ggmlFile = "tiny_en_acft_q8_0.bin.not.tflite"
)

val ENGLISH_MODELS: List<ModelLoader> = listOf(
    ModelBuiltInAsset(
        name = R.string.tiny_en_name,
        ggmlFile = "tiny_en_acft_q8_0.bin.not.tflite"
    ),

    ModelDownloadable(
        name = R.string.base_en_name,
        ggmlFile = "base_en_acft_q8_0.bin",
        checksum = "e9b4b7b81b8a28769e8aa9962aa39bb9f21b622cf6a63982e93f065ed5caf1c8"
    ),
    ModelDownloadable(
        name = R.string.small_en_name,
        ggmlFile = "small_en_acft_q8_0.bin",
        checksum = "58fbe949992dafed917590d58bc12ca577b08b9957f0b3e0d7ee71b64bed3aa8"
    ),
)

val MULTILINGUAL_MODELS: List<ModelLoader> = listOf(
    ModelDownloadable(
        name = R.string.tiny_name,
        ggmlFile = "tiny_acft_q8_0.bin",
        checksum = "07aa4d514144deacf5ffec5cacb36c93dee272fda9e64ac33a801f8cd5cbd953"
    ),
    ModelDownloadable(
        name = R.string.base_name,
        ggmlFile = "base_acft_q8_0.bin",
        checksum = "e44f352c9aa2c3609dece20c733c4ad4a75c28cd9ab07d005383df55fa96efc4"
    ),
    ModelDownloadable(
        name = R.string.small_name,
        ggmlFile = "small_acft_q8_0.bin",
        checksum = "15ef255465a6dc582ecf1ec651a4618c7ee2c18c05570bbe46493d248d465ac4"
    ),
)