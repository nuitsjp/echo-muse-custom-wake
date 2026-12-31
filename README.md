# echo-muse-custom-wake

On-device custom wake-word library for [Echo Muse](https://github.com/nuitsjp/echo-muse) (Amazon Echo Show 5 2nd Gen, 960×480 landscape touchscreen, Android 9+ / API 28+).

Everything from voice enrollment to 4-head ensemble training and live detection runs completely on the device—no PC, local HTTP server, or cloud wake-word training service required.

## Features

- **Hands-free guided enrollment**: Room background noise (3 × 4 s), close-range wake word (5×), far-field wake word (3×), everyday non-wake speech (2 × 4 s), and optional confusing-phrase capture (4 s). Raw 16 kHz PCM is held only in memory to extract multi-condition ONNX waveform variants and zeroed immediately.
- **Fast on-device C++17 ARM NEON training**: Prebuilt `libcustom_wake_trainer.so` for `armeabi-v7a` and `arm64-v8a` (no Android NDK required to build consuming apps) trains a 4-head upper-trimmed-mean bottleneck ensemble against bundled negative speech/noise embeddings (`negatives.bin`) in ~30 seconds on Echo Show 5 (`armeabi-v7a`).
- **Muse conversational wizard commands**: Exposes 7 `wakeword.*` device command specs (`wakeword.status`, `wakeword.set_draft`, `wakeword.start_enrollment`, `wakeword.select`, `wakeword.set_sensitivity`, `wakeword.rename`, `wakeword.remove_member`) and a concise one-question-at-a-time device guide section.
- **5.5-inch smart display UI**: Drop-in `CustomWakeView`, `WakeDialogView`, and `ProgressRingView` with large glanceable typography, live countdown progress rings and bars, 5-level responsiveness control, and family management screens (Japanese & English).
- **Decoupled from `muse-gadget-android`**: Communicates with the host app only through `StandardWakeDetector` and `CustomWakeHost` interfaces.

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
    implementation("com.github.nuitsjp:echo-muse-custom-wake:v0.1.0")
}
```

See `echo-muse/app/build.gradle.kts` for the `prepareWakeAssets` Gradle task that downloads and verifies `melspectrogram.onnx` and `embedding_model.onnx` into `assets/wake/` at build time.

## Building & Testing Locally

```powershell
# Run unit tests (downloads ONNX models into build/generated/testWakeAssets for tests only)
.\gradlew.bat testDebugUnitTest

# Build release AAR and install to local Maven repository (~/.m2)
.\gradlew.bat -PreleaseVersion=v0.1.0 assembleRelease publishToMavenLocal
```

To rebuild `libcustom_wake_trainer.so` from `src/main/cpp/wake_trainer_jni.cpp` (requires Android NDK & CMake):

```powershell
pwsh scripts/build-native.ps1
```

## License

Released under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for third-party dataset and library attributions.
