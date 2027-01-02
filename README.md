# echo-muse-custom-wake

Headless on-device custom wake-word engine for Android (Android 9+ / API 28+), built for [Echo Muse](https://github.com/nuitsjp/echo-muse).

Everything from utterance capture and waveform augmentation to 4-head ensemble training and streaming detection runs completely on the device—no PC, local HTTP server, cloud wake-word training service, or Android NDK required for app builds. UI screens, navigation, audio cues, and conversational commands stay in the host application.

## Features

- **Pure headless engine**: Zero `android.view`, `res/`, `AudioTrack`, or chat-protocol coupling. Host apps own their UI, navigation, audio output/echo suppression, and standard wake-word switching.
- **Hands-free guided enrollment & draft-safe persistence**: Provides `GuidedEnrollment` plans, single-utterance capture with speech-boundary/clipping detection and Silero VAD human-speech verification, in-memory multi-condition ONNX waveform augmentation (room reverb, far-field attenuation, speaking-rate shifts) with immediate raw PCM zeroing, and `SpeakerDraft` + atomic `commitNewProfile` / `commitAddedSpeaker` transactions so cancelling mid-enrollment never alters persisted profiles.
- **Fast on-device C++17 ARM NEON training**: Prebuilt `libcustom_wake_trainer.so` for `armeabi-v7a` and `arm64-v8a` trains a 4-head upper-trimmed-mean bottleneck ensemble against bundled quantized negative speech, office, keyboard-typing, click, and tabletop-impact embeddings (`negatives.bin`) in ~30 seconds on Amazon Echo Show 5 2nd Gen (`armeabi-v7a`).
- **Encapsulated streaming audio session with lazy VAD gating**: `CustomWakeAudioSession` handles 16 kHz / 24 kHz / 48 kHz PCM feature extraction, active enrollment capture, debounced live testing, and standby inference on the host's audio thread—verifying candidate hits lazily against bundled Silero VAD v6 (`silero_vad_16k_op15.onnx`, zero steady-state standby CPU overhead) to block non-speech transients such as keyboard typing.
- **Fail-fast asset validation**: `WakeEngine.verifyRequiredAssets()` checks `melspectrogram.onnx`, `embedding_model.onnx`, `negatives.bin`, and `silero_vad_16k_op15.onnx` upfront.

> **Verification note**: Verified on physical Amazon Echo Show 5 2nd Gen (`armeabi-v7a`). The `arm64-v8a` native library is built and included in the AAR, but has not been verified on physical `arm64-v8a` hardware.

## Installation (JitPack)

### 1. Add JitPack to `settings.gradle.kts`

```kotlin
dependencyResolutionManagement {
    repositories {
        google()
        mavenCentral()
        maven("https://jitpack.io") {
            content {
                includeModule("com.github.nuitsjp", "echo-muse-custom-wake")
            }
        }
    }
}
```

### 2. Add the dependency and build-time ONNX asset task to `app/build.gradle.kts`

The published AAR does **not** redistribute `melspectrogram.onnx` or `embedding_model.onnx` from openWakeWord v0.5.1. Fetch and SHA-256 verify them into `assets/wake/` at app build time (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license terms):

```kotlin
dependencies {
    implementation("com.github.nuitsjp:echo-muse-custom-wake:v0.2.4")
}
```

See `echo-muse/app/build.gradle.kts` for the `prepareWakeAssets` Gradle task that downloads and verifies `melspectrogram.onnx` and `embedding_model.onnx` into `assets/wake/` at build time.

## Building & Testing Locally

```powershell
# Run unit tests (downloads ONNX models into build/generated/testWakeAssets for tests only)
.\gradlew.bat testDebugUnitTest

# Build release AAR and install to local Maven repository (~/.m2)
.\gradlew.bat "-PreleaseVersion=v0.2.4" assembleRelease publishToMavenLocal
```

To rebuild `libcustom_wake_trainer.so` from `src/main/cpp/wake_trainer_jni.cpp` (requires Android NDK & CMake):

```powershell
pwsh scripts/build-native.ps1
```

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party dataset and library attributions.
