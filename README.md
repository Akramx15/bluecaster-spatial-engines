# bluecaster-spatial-engines

Native Rust 3D active upmixer stages and an ONNX AI 4-stem spatializer built for [BlueCaster / A2DP-Windows-Bridge](https://github.com/Akramx15/A2DP-Windows-Bridge).

All stages communicate over `stdin` / `stdout` using raw interleaved stereo `f32le` PCM at `48 kHz` (`1024`-frame blocks) and emit a `READY` banner on `stderr`.

## Stages

| Engine | Implementation | Notes |
|---|---|---|
| `compass-dirac` | `src/engines/compass_dirac.rs` | COMPASS / DirAC-style time-frequency spatial decomposition into 7 planes (`C, FL, FR, SL, SR, TFL, TFR`) |
| `avendano-jot` | `src/engines/avendano_jot.rs` | Avendano-Jot inter-channel coherence / panning separation |
| `freesurround` | `src/engines/freesurround.rs` | Matrix-based active surround steering |
| `ambisonic-icc` | `src/engines/ambisonic_icc.rs` | Ambisonic ICC-guided upmixing |
| `spatial-ai-stems` | `ai-stems/stream.py` | Stage 5 AI 4-stem (`drums`, `bass`, `other`, `vocals`) separation via dynamic SCNet (`rostrumstudios/scnet`, `T=128`, ONNX Runtime CPU) with strict constant-latency monotonic FIFO |

## Binaural Renderers

- **`sony-personal`** (`src/renderers/sony_personal.rs`): Optional dynamic loader for `libxm6_experimental.dll` inside `--assets` (proprietary asset, not redistributed here). Automatically falls back to `open-binaural` if unavailable or on error.
- **`open-binaural`** (`src/renderers/open_binaural.rs`): Valve Steam Audio **v4.8.1** (`phonon.dll`, AVX2, bilinear HRTF interpolation, RMS normalization).

## External Runtime Binaries (Not Committed to Git)

Large runtime binaries are excluded via `.gitignore` to keep the repository lightweight:

- `assets/phonon.dll` (~50.5 MiB) — Valve Steam Audio v4.8.1 runtime (`phonon.dll`). Obtain from the official Steam Audio v4.8.1 release and place it in `assets/phonon.dll` (or alongside your installed stage folder).
- `scnet.onnx` (~40.8 MiB) — Dynamic SCNet ONNX model (`rostrumstudios/scnet`, MIT, `TIME_FRAMES=128`). Place it in your `spatial-ai-stems` stage directory (e.g., `%APPDATA%\BlueCaster\stages\spatial-ai-stems\scnet.onnx`).
- `libxm6_experimental.dll` — Proprietary user-supplied runtime asset (never redistributed in this repo).

## Build & Test

```powershell
cargo clippy --all-targets -- -D warnings
cargo test --release
cargo build --release
```

Run a Rust stage manually:

```powershell
.\target\release\bluecaster-spatial.exe --engine compass-dirac --assets ..\experimental-stft --config CONFIG.json
```

Controls supported in `CONFIG.json`:
- `center_focus` (`0.0..=1.0`)
- `ambience_spread` (`0.0..=1.0`)
- `height_lift` (`0.0..=1.0`)
- `renderer` (`"sony-personal"` | `"open-binaural"`)
- `correction` (`"none"` | `"sony-xm6-ba"` | `"autoeq-wh1000xm6"`)

## License

MIT OR Apache-2.0 for the source code in this repository. External runtime binaries (`phonon.dll`, `scnet.onnx`, etc.) retain their respective upstream licenses.
