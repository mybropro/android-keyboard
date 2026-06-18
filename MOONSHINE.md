# Moonshine integration plan

Branch goal: replace the whisper.cpp/ggml voice-input engine with **Moonshine** (English),
keeping whisper for other languages. Moonshine measured ~2× faster than whisper-tiny on CPU
with equal-or-better accuracy (see session benchmarks), and is the highest-value lever found.

## Bindings decision: use sherpa-onnx Kotlin API (do NOT roll our own)

| Path | Effort | Native size (arm64) | Notes |
|---|---|---|---|
| **sherpa-onnx (chosen)** | a few hundred lines of Kotlin glue | ~19 MB (.so: ORT 15 + JNI 3.7) | Official Kotlin `OfflineRecognizer` + `OfflineMoonshineModelConfig`; Moonshine EN v1 supported; `tokens.txt` shipped, detok in native. Apache-2.0. |
| official `ai.moonshine:moonshine-voice` | Gradle dep + their API | similar (ORT `.ort`) | First-party but pre-1.0 (0.0.x), API churn. Backup option. |
| roll-your-own over onnxruntime-android | ~500–1200 LoC | ~15 MB | You reimplement the KV-cache autoregressive decode loop + byte-level BPE detok. Only saves ~3.7 MB. Not worth it. |

- whisper.cpp has **no** Moonshine support (ggml-org/whisper.cpp#2651 still open) — so the ggml route is out.
- Distribution: prebuilt `sherpa-onnx-1.13.3.aar` from GitHub Releases (bundles Kotlin + `.so` for all ABIs). No Maven Central; JitPack exists but lags. Treat the local AAR as the dependable path — same pattern as the existing `libs/vad-release.aar`.
- Model: `sherpa-onnx-moonshine-tiny-en-int8` (preprocess/encode/uncached_decode/cached_decode `.onnx` + `tokens.txt`). `moonshine-base-en-int8` is the higher-accuracy / more noise-robust option at ~whisper-tiny speed.
- Loading: `OfflineRecognizer(assetManager=null, config=...)` takes **absolute file paths** → download model to `filesDir` (keeps APK lean, matches existing GGUF-on-filesystem pattern). Call pattern: `createStream()` → `acceptWaveform(FloatArray, 16000)` → `decode(stream)` → `getResult(stream).text`.

## Integration map (drop-in behind existing interfaces)

The app depends on the concrete `WhisperGGML` reached only via `ModelLoader.loadGGML(...)`. Introduce
an interface and have both engines implement it. Audio flow and result/partial propagation are
engine-agnostic and need **no change**.

**Add:**
- `ggml/SpeechRecognizer.kt` — interface: `suspend infer(samples, prompt, languages, bailLanguages, decodingMode, suppressNonSpeechTokens, partialResultCallback): String`, `cancel()`, `suspend close()` (the current `WhisperGGML` contract).
- `ggml/MoonshineRecognizer.kt` — `class MoonshineRecognizer(config) : SpeechRecognizer`, wraps sherpa-onnx `OfflineRecognizer`; ignores the whisper-only params (`prompt`/`languages`/`bailLanguages`/`decodingMode`/`suppressNonSpeechTokens`); never throws `BailLanguageException`. Non-streaming → either no partials, or simulate by chunked re-decode (partials are optional in the contract).
- `MoonshineModelLoader : ModelLoader` (in `types/ModelData.kt`) — resolves the ~5 model files (not one `Buffer`); `exists()`/`getRequiredDownloadList()` check all files.
- Model artifacts under `voiceinput-shared/src/main/ml/` (or new assets dir) + keep `.onnx` uncompressed (`noCompress 'onnx'` or copy-to-filesDir first run).

**Change:**
- `WhisperGGML` → `: SpeechRecognizer`.
- `whisper/ModelManager.kt` — widen `loadedModels`/`obtainModel` from `WhisperGGML` to `SpeechRecognizer`.
- `types/ModelData.kt` — `ModelLoader.loadGGML` return type → `SpeechRecognizer` (3 impls).
- `voiceinput-shared/build.gradle` — add the sherpa-onnx AAR (mirror the `vad-release.aar` local-AAR line ~97).
- App-layer config assembly (where `MultiModelRunConfiguration` is built) — route **English-only → MoonshineModelLoader**, other languages → existing whisper loaders.

**No change:** `AudioRecognizer.kt` (FloatArray in / String out), `RecognizerView.kt`,
`AudioRecognizerListener`, `MultiModelRunner.kt` (the bail-switch branch is simply dormant for
Moonshine when `languageSpecificModels` is empty), `native/jni/` (whisper fallback untouched;
sherpa is a prebuilt AAR, not compiled into the existing CMake target).

## Multilingual seam
Cleanest split is at **config-assembly time**: if the user's voice-input language set is
English-only → Moonshine; otherwise keep the whisper primary model. `MultiModelRunner` needs no
structural change because Moonshine's `infer` ignores the whisper-only args and never bails.

## Open questions / risks
- Multilingual Moonshine v2 (2-file export) not yet supported in sherpa-onnx (#3231) — English v1 only for now; fine, whisper covers other languages.
- Partial-result UX: Moonshine is offline/non-streaming. Decide: show no partials, or chunked re-decode for a running display.
- APK size: +~19 MB native per ABI (arm64) — use ABI splits / `abiFilters`. Plus model (~tens of MB) downloaded to filesDir.
- License: Moonshine English weights MIT; sherpa-onnx Apache-2.0; bundled onnxruntime MIT. Multilingual Moonshine weights are non-commercial — do not ship those.

## Status: implemented

- `ggml/SpeechRecognizer.kt` interface; `WhisperGGML` and `MoonshineRecognizer` both implement it.
  `ModelLoader.loadGGML` → `loadRecognizer(): SpeechRecognizer`; `ModelManager` typed to the
  interface. `MultiModelRunner` is unchanged (engine-agnostic).
- **Opt-in, default unchanged.** Whisper tiny-en stays the default English engine. A new
  `USE_MOONSHINE_ENGLISH` setting (toggle in Voice Input settings) opts in. When on (and no model
  imported), `ResourceHelper.tryFindingVoiceInputModelForLocale` returns `MOONSHINE_ENGLISH_MODEL`
  for English; the backend swaps automatically via `loadRecognizer()`. Nothing else changes.
- The engine difference is contained entirely in `loadRecognizer()` behind `SpeechRecognizer`; the
  rest of the selection path (import/fallback) is whisper's existing mechanism, untouched.
- sherpa-onnx AAR dependency. Model downloaded on first use (below).

On-device result (Pixel 9a, ~22 s clip): Moonshine **839 ms** vs whisper beam-5 **3905 ms**
(~4.7×), lossless, accuracy on par or better.

## Build & install (fork)

1. Fetch the sherpa-onnx AAR into the `libs` flatDir (sherpa-onnx has no Maven artifact; the AAR is
   a binary, intentionally not committed — `libs` is the android-libs submodule):
   ```
   curl -L -o libs/sherpa-onnx.aar \
     https://github.com/k2-fsa/sherpa-onnx/releases/download/v1.13.3/sherpa-onnx-1.13.3.aar
   ```
2. `./gradlew assembleUnstableDebug` (requires the NDK version pinned in `build.gradle`).
   Output: `build/outputs/apk/unstable/debug/`. Installs as the `.unstable` dev build, coexisting
   with an official FUTO install. (Add `ndk { abiFilters 'arm64-v8a' }` to `defaultConfig` for a
   smaller single-ABI personal build.)
3. Enable the keyboard, grant mic permission. Voice input uses whisper by default; turn on
   **Settings → Voice Input → "Use Moonshine for English (faster)"** to switch. The model downloads
   (~119 MB) on first use after enabling.

No debug/telemetry code is in this branch (the timing suffix lived only on the speedup branches).

## Model delivery: downloaded on first use

The ~119 MB model is NOT bundled. `ModelMoonshineDownloadable` fetches the 5 files from HuggingFace
into `filesDir/moonshine-tiny-en-int8/` on first voice-input use (SHA-256 verified, `.part` +
atomic rename), via the generic `ModelLoader.ensureDownloaded` hook; `VoiceInputAction` shows a
download-progress message before recognition starts.

**Trade-off / upstream note:** this needs the `INTERNET` permission, which upstream FUTO deliberately
does NOT ship (it even `tools:node="remove"`s `ACCESS_NETWORK_STATE`; voice models are imported
manually from keyboard.futo.org). The added permission is flagged in `AndroidManifest.xml`. An
upstream-friendly alternative that keeps the no-network stance: ship the model in the
`voice-input-models` submodule (bundled, like the built-in whisper tiny-en), or extend the existing
manual-import flow to accept the Moonshine file set — either avoids `INTERNET` at the cost of APK
size or import UX. The download path is the right call for a fork; the submodule path is likely the
right call for an upstream PR.

## Remaining before upstream PR
- **Decide model delivery for upstream** (download vs. submodule vs. manual import — see above).
- **ABIs:** release/playstore should ship all ABIs (sherpa AAR includes them) or use ABI splits;
  only the dev flavor is arm64-only here.
- **Partial results:** Moonshine is offline/non-streaming so no live partials. At <1 s finalization
  this is likely fine; if desired, simulate with VAD-segmented chunks.
- **Tests / settings copy:** verify the model-picker shows "English (Moonshine, default)" correctly
  and that switching to a whisper English model still works.
