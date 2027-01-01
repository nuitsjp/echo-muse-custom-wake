# Third-Party Notices

`echo-muse-custom-wake` is licensed under the [MIT License](LICENSE).
The published AAR bundles `libcustom_wake_trainer.so` (C++17 NEON native trainer compiled from this repository for `armeabi-v7a` and `arm64-v8a`), `assets/wake/silero_vad_16k_op15.onnx` (Silero VAD v6.3 16 kHz speech-presence verification model), and `assets/wake/negatives.bin` (quantized 96-dimensional embeddings only; no audio waveforms), and links the runtime dependencies below.

---

## 1. Silero VAD (`v6.3` — `silero_vad_16k_op15.onnx`)

- **Repository**: <https://github.com/snakers4/silero-vad> (tag `v6.3`, commit `63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01`)
- **Copyright**: Copyright (c) 2020-present Silero Team
- **License**: MIT License (<https://github.com/snakers4/silero-vad/blob/v6.3/LICENSE>)
- **Usage**: `src/main/assets/wake/silero_vad_16k_op15.onnx` is bundled unchanged for offline 16 kHz human speech-presence verification during wake-word enrollment and detection.

```text
MIT License

Copyright (c) 2020-present Silero Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Google FLEURS (`ja_jp` and `en_us` dev subsets)

- **Repository**: <https://huggingface.co/datasets/google/fleurs>
- **Copyright**: Google LLC
- **License**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Usage**: `src/main/assets/wake/negatives.bin` includes quantized 96-dimensional speech embeddings derived from subsets of `ja_jp` and `en_us` for on-device negative training and validation. No original audio waveforms are included.

---

## 3. DEMAND: Diverse Environments Multichannel Acoustic Noise Database (`DLIVING`, `DKITCHEN`, and `OOFFICE` 16 kHz subsets)

- **Repository**: <https://zenodo.org/records/1227121>
- **Authors**: Joachim Thiemann, Nobutaka Ito, and Emmanuel Vincent
- **License**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Usage**: `src/main/assets/wake/negatives.bin` includes quantized 96-dimensional background and office noise embeddings derived from `DLIVING`, `DKITCHEN`, and `OOFFICE` combined with synthetic room noise features. No original audio waveforms are included.

---

## 4. Public Keyboard, Mouse, and Desk-Impact Datasets (Quantized Embeddings in `negatives.bin`)

`src/main/assets/wake/negatives.bin` also includes quantized 96-dimensional negative embeddings extracted from the following open-licensed typing, click, and tabletop impact recordings (no audio waveforms are distributed):

- **Mechvibes Built-in Sound Packs**: Keyboard sounds from Mechvibes (<https://mechvibes.com>, <https://github.com/hainguyents13/mechvibes/tree/main/soundpacks>), Copyright (c) Hải Nguyễn — Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Keystroke-Datasets**: <https://github.com/JBFH-Dev/Keystroke-Datasets>, Copyright (c) 2023 Josh (Joshua Harrison, Ehsan Toreini, and Maryam Mehrnezhad) — [MIT License](https://github.com/JBFH-Dev/Keystroke-Datasets/blob/main/LICENSE):
  ```text
  MIT License

  Copyright (c) 2023 Josh

  Permission is hereby granted, free of charge, to any person obtaining a copy
  of this software and associated documentation files (the "Software"), to deal
  in the Software without restriction, including without limitation the rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
  SOFTWARE.
  ```
- **Wikimedia Commons CC BY 4.0 Audio**:
  - `File:WWS MacintoshSE30typing.ogg` (<https://commons.wikimedia.org/wiki/File:WWS_MacintoshSE30typing.ogg>) by Work With Sounds / Torsten Nilsson — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  - `File:Clicking (Gravity Sound).wav`, `File:Hollow log knocking (Gravity Sound).wav`, `File:Open drawer (Gravity Sound).wav`, and `File:Close door (Gravity Sound).wav` (<https://commons.wikimedia.org/wiki/Category:Audio_files_by_Gravity_Sound>) by Gravity Sound — [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **CC0 1.0 & Public Domain Sound Recordings**: OpenGameArt.org (`unicaegames`, `1j01`, `Kenney`, `StarNinjas`, `LFA`, `rubberduck`), Freesound.org (`aliyahb`, `Sadiquecat`, `JonasTisell`, `brktkrgll`, `j1987`, `OwlStorm`, `Pixeliota`, `sidequesting`, `kyles`, `CantikFrantik`), and Wikimedia Commons (`stephan` / pdsounds.org, `Yuyudevil`) — [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/) / Public Domain.

---

## 5. Runtime Maven Dependencies

- **ONNX Runtime Android 1.24.3** (`com.microsoft.onnxruntime:onnxruntime-android`), Copyright (c) Microsoft Corporation — [MIT License](https://github.com/microsoft/onnxruntime/blob/v1.24.3/LICENSE) and [ThirdPartyNotices.txt](https://github.com/microsoft/onnxruntime/blob/v1.24.3/ThirdPartyNotices.txt)
- **Kotlin Coroutines** (`org.jetbrains.kotlinx:kotlinx-coroutines-core`, `kotlinx-coroutines-android`) — Apache License 2.0

---

## 6. Consumer-Fetched Feature Extraction Models (Not Bundled in Published AAR)

Host apps fetch `melspectrogram.onnx` and `embedding_model.onnx` directly from **openWakeWord v0.5.1** (<https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1>, David Scripka and contributors) at app build time with SHA-256 verification. These two files are **not** bundled in the published `echo-muse-custom-wake` AAR. See the [openWakeWord license section](https://github.com/dscripka/openWakeWord#license) (CC BY-NC-SA 4.0) and [openWakeWord issue #348](https://github.com/dscripka/openWakeWord/issues/348) before redistributing an app APK containing those files.
