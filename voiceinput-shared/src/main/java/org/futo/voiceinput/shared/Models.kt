package org.futo.voiceinput.shared

import org.futo.voiceinput.shared.types.ModelBuiltInAsset
import org.futo.voiceinput.shared.types.ModelDownloadable
import org.futo.voiceinput.shared.types.ModelLoader
import org.futo.voiceinput.shared.types.ModelMoonshineDownloadable
import org.futo.voiceinput.shared.types.MoonshineFile

// Moonshine v2 Medium Streaming (245M, ~6.65% Open ASR avg WER) via official moonshine-voice SDK.
// Opt-in alternative English voice model enabled via USE_MOONSHINE_ENGLISH; downloaded on first use
// (~269 MB total across 8 files, SHA-256 verified) into filesDir/moonshine-v2-medium-en/.
private const val MOONSHINE_BASE_URL =
    "https://huggingface.co/moonshine-ai/moonshine-voice-assets/resolve/main/model/medium-streaming-en/quantized_26_11_07"

val MOONSHINE_ENGLISH_MODEL: ModelLoader = ModelMoonshineDownloadable(
    name = R.string.moonshine_en_name,
    dirName = "moonshine-v2-medium-en",
    files = listOf(
        MoonshineFile("adapter.ort", "$MOONSHINE_BASE_URL/adapter.ort",
            "cbc25da09b781d3c7e4519fe7e7869d47caa6659e73b7d6f3dcc00613a5947af"),
        MoonshineFile("cross_kv.ort", "$MOONSHINE_BASE_URL/cross_kv.ort",
            "5a93856515ee2ba577ab968f1238a55b84e6d4cc55b005f7d82d618d7b2db0fc"),
        MoonshineFile("decoder_kv.ort", "$MOONSHINE_BASE_URL/decoder_kv.ort",
            "83916c35fe11999ab1034cbc840602268b4f054282d4d7e0376ff2e55dcd4810"),
        MoonshineFile("encoder.ort", "$MOONSHINE_BASE_URL/encoder.ort",
            "7886fa918eb1178c71fb1dbf4f5c3446f540c41270c6779f131c5c2a4ea5fb93"),
        MoonshineFile("frontend.model.ort", "$MOONSHINE_BASE_URL/frontend.model.ort",
            "70d3b8de94e3b8e3b81b0fbb019e32a67d3eb40a174292e0db2e3536bdd833ba"),
        MoonshineFile("frontend.weights.ort", "$MOONSHINE_BASE_URL/frontend.weights.ort",
            "627934b415c8db6f275a14e59ff419436b27279e00bbc8ea30a274973dfc6dec"),
        MoonshineFile("streaming_config.json", "$MOONSHINE_BASE_URL/streaming_config.json",
            "28e83b7a28e91472692a035e0dae3116422ae43aeb2bef5ed822c44ce89b88af"),
        MoonshineFile("tokenizer.bin", "$MOONSHINE_BASE_URL/tokenizer.bin",
            "6884b35fd6377d4c4d32336a0bc152f36b64d1e45b6503683cdc238250a8472d"),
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