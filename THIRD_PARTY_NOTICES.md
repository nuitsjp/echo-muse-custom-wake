# Third-Party Notices

`echo-muse-custom-wake` is licensed under the [MIT License](LICENSE).
The published AAR bundles `libcustom_wake_trainer.so` (C++17 NEON native trainer compiled from this repository for `armeabi-v7a` and `arm64-v8a`) and `assets/wake/negatives.bin` (quantized embeddings only; no audio waveforms), and links the runtime dependencies below.

---

## 1. Google FLEURS (`ja_jp` and `en_us` dev subsets)

- **Repository**: <https://huggingface.co/datasets/google/fleurs>
- **Copyright**: Google LLC
- **License**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Usage**: `src/main/assets/wake/negatives.bin` includes quantized 96-dimensional speech embeddings derived from subsets of `ja_jp` and `en_us` for on-device negative training and validation. No original audio waveforms are included.

---

## 2. DEMAND: Diverse Environments Multichannel Acoustic Noise Database (`DLIVING` and `DKITCHEN` 16 kHz subsets)

- **Repository**: <https://zenodo.org/records/1227121>
- **Authors**: Joachim Thiemann, Nobutaka Ito, and Emmanuel Vincent
- **License**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Usage**: `src/main/assets/wake/negatives.bin` includes quantized 96-dimensional background noise embeddings derived from `DLIVING` and `DKITCHEN` combined with synthetic room noise features. No original audio waveforms are included.

---

## 3. Runtime Maven Dependencies

- **ONNX Runtime Android 1.24.3** (`com.microsoft.onnxruntime:onnxruntime-android`), Copyright (c) Microsoft Corporation — [MIT License](https://github.com/microsoft/onnxruntime/blob/v1.24.3/LICENSE) and [ThirdPartyNotices.txt](https://github.com/microsoft/onnxruntime/blob/v1.24.3/ThirdPartyNotices.txt)
- **Kotlin Coroutines** (`org.jetbrains.kotlinx:kotlinx-coroutines-core`, `kotlinx-coroutines-android`) — Apache License 2.0

---

## 4. Consumer-Fetched Feature Extraction Models (Not Bundled in Published AAR)

Host apps fetch `melspectrogram.onnx` and `embedding_model.onnx` directly from **openWakeWord v0.5.1** (<https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1>, David Scripka and contributors) at app build time with SHA-256 verification. These two files are **not** bundled in the published `echo-muse-custom-wake` AAR. See the [openWakeWord license section](https://github.com/dscripka/openWakeWord#license) (CC BY-NC-SA 4.0) and [openWakeWord issue #348](https://github.com/dscripka/openWakeWord/issues/348) before redistributing an app APK containing those files.
