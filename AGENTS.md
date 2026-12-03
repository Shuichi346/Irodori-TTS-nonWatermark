# AGENTS.md

Repository-specific instructions for this fork.

- Keep inference free of SilentCipher initialization and post-processing. The shared implementation is `irodori_tts/inference_runtime.py`; `infer.py` and both Gradio apps use it.
- Keep SilentCipher out of `pyproject.toml`, `requirements.txt`, and `uv.lock`; do not restore its wrapper or watermark stage when incorporating upstream changes.
- Preserve the DACVAE mono decoder passthrough in `irodori_tts/codec.py`. See `NOTES.md` for its role and the distinction from the removed SilentCipher stage.
- Keep `pyproject.toml`, `requirements.txt`, and `uv.lock` consistent when changing dependencies. Preserve unrelated pinned versions and minimize lockfile churn.
- Keep Python support at `>=3.13` in `pyproject.toml` and `uv.lock`, and keep `.python-version` at `3.13`. Retain the Python 3.13 setup path when incorporating upstream changes.
- Use uv for setup and execution. The macOS setup command is `uv sync --locked --python 3.13 --extra cpu`; run entry points with `uv run --no-sync` after selecting a backend extra.
- Preserve these dependency ranges in both manifests and applicable backend extras: `torch>=2.11.0,<2.16.0`, `torchaudio>=2.11.0,<2.12.0`, `torchcodec>=1.0.0,<1.1.0`, and optional `torchao>=0.18.0,<0.19.0`. Do not replace them with upstream's older pins or widen them automatically during an upstream update. Exact versions belong in `uv.lock`; see the 2026-12-03 PyTorch audio stack entry in `NOTES.md` for compatibility evidence.
- Preserve CPU TorchCodec sources for Linux/Windows audio I/O and let the existing backend indexes resolve compatible PyTorch/Triton versions. Do not reintroduce the legacy `pytorch-triton-rocm` package or the obsolete XPU Triton 3.6 pin.
- Keep `README.md` and `README_ja.md` aligned with the current fork's setup, version ranges, usage, and language navigation. Preserve useful upstream feature documentation, but omit obsolete instructions, strikethrough feature claims, and implementation history from the READMEs. Record behavior changes in `CHANGELOG.md` and implementation rationale or verification limits in `NOTES.md`.
- For inference-runtime changes, run `ruff check irodori_tts/inference_runtime.py`. For dependency changes, also run `uv lock --check` with a supported, available Python interpreter.
