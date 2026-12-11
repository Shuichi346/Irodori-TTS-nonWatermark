# Changelog

## 2026-12-11

### Changed

- Integrated upstream v5 through `671c62b`: separate Voice/Style captions, inline and scoped tags, continuation, tag-aware duration prediction, and the `predict_seconds` API / `--predict-seconds` CLI.
- Updated RF/MeanFlow sampling, checkpoint loading/export, quantization, dataset preparation, and modular training with v5 recipes and upstream tests.
- Replaced the separate Gradio apps with the unified v5 interface; removed obsolete v2-v4 recipes, emoji palette and two-pass length-check code. Inference now accepts v5 checkpoints only; published v4.1 weights can initialize RF training.
- Required Gradio 6 and included training subpackages in distributions. Preserved Python 3.13, PyTorch/audio dependency ranges and backend sources, the DACVAE mono passthrough, and inference without SilentCipher.
- Updated English/Japanese usage documentation and the bundled input-writing skill for this fork; documented the compatible LoRA dependencies and the server's locked v5 setup.

### Fixed

- Updated PEFT to locked version 0.21.0 with a 0.21-series requirement in both manifests, restoring LoRA compatibility with TorchAO 0.18 while preserving all unrelated package versions.
- Made the persistent-worker dataset test tokenizer picklable with macOS multiprocessing and used explicit local IPv4 rendezvous for the CPU distributed test.

## 2026-12-03

### Added

- Integrated upstream through `f01c08c`, adding optional sampling progress and cancellation callbacks to RF, MeanFlow, and single-request and batch inference.
- Added a Japanese README and language navigation between the English and Japanese documentation.

### Changed

- Updated the locked macOS stack to PyTorch 2.15.0, TorchAudio 2.11.1, TorchCodec 1.0.0, and TorchAO 0.18.0. Aligned both dependency manifests and all backend extras with their stable-ABI compatibility ranges while retaining Python 3.13 and inference without SilentCipher.
- Updated the existing backend locks to their available compatible releases, relaxed the obsolete XPU Triton pin, removed the legacy ROCm Triton package, and selected CPU TorchCodec wheels for Linux/Windows audio I/O.
- Aligned the README with the fork's current setup, dependency ranges, watermark-free inference, batch API, and training tokenizer behavior. Recorded the fork's upstream-update preservation rules in `AGENTS.md`.

### Fixed

- Used exported checkpoints' bundled tokenizer and embedded text encoder configuration when starting or resuming training, including the base checkpoint for LoRA resumes.

## 2026-11-11

### Changed

- Merged upstream through `3822056`, including cross-request batch synthesis, reference latent caching, rare-token splitting, configurable SDPA priority, and the optional two-pass length check. Kept SilentCipher out of single-request and batch inference.
- Raised the minimum and default Python version to 3.13 and updated SentencePiece to the 0.2 series for compatible wheels.
- Documented the locked Python 3.13 setup and added a text-only CLI quick start for macOS.

## 2026-10-23

### Added

- Added macOS Finder metadata, AppleDouble resource forks, and filesystem service artifacts to `.gitignore`.

### Removed

- Removed SilentCipher initialization and watermark encoding from the shared inference runtime used by the CLI and both Gradio apps.
- Removed the SilentCipher wrapper, watermark status logging, watermark stage timing, and missing-watermark warnings.
- Removed SilentCipher from both dependency manifests and the lockfile, along with its unused dependencies `blinker`, `flask`, `itsdangerous`, and `pyaml`.

### Changed

- Returned generated audio directly after codec decoding and optional tail trimming, without an additional flag.
- Added a short fork-specific README section while preserving the upstream documentation.
