# Notes

## 2026-12-11 — v5 integration

Integrated [upstream `671c62b`](https://github.com/Aratako/Irodori-TTS/commit/671c62b), including the v5 release and subsequent duration-prediction CLI and input-writing skill updates. The model, checkpoint format, training configuration, and request fields follow v5. Old inference checkpoints and configuration keys are rejected; the published v4.1 checkpoint reader is retained only for RF training initialization. The unified Gradio app replaces the separate VoiceDesign app.

The runtime has no SilentCipher import, construction, output processing, status logging, or missing-watermark warning. Its public exports remain available to the API server. The codec's existing mono decoder passthrough is unchanged. Python `>=3.13`, `.python-version`, the four PyTorch/audio ranges, backend indexes and CPU TorchCodec sources are preserved. Gradio's minimum is 6, and setuptools discovers `irodori_tts*` so installations include the new training subpackage.

The adjacent Server fork is updated separately through official server `274f55f`. After the user published this core update as `68f0ff6aa959e7eb2165b301243f44b56d4946f5`, the server lock was refreshed to that revision. Standard locked sync now installs v5 from the nonWatermark Git source without a local editable override. See the server's `NOTES.md` for locked-install validation and remaining limits.

Verification covers offline tiny models rather than the released pretrained checkpoint. MPS RF and MeanFlow sampling passed with two batched rows, unequal lengths and progress callbacks. Gradio started on localhost and its Voice caption and continuation forms appeared in the built-in browser. All CLI help commands and the wheel build passed; the wheel contains the training modules and no SilentCipher wrapper. The fork-specific regression test checks exact codec output for two requests with two candidates, both decode modes and tail trimming on/off, including the absence of watermark messages/stages. The macOS dataset worker fixture is module-scoped so spawn can pickle it. The single-host CPU distributed test uses static IPv4 rendezvous and the macOS loopback interface: the default standalone rendezvous stalled in an IPv6 reverse-DNS lookup on this host. This changes only the test launcher, not training behavior. [PyTorch documents explicit Gloo interface selection](https://docs.pytorch.org/docs/2.15/distributed.html#choosing-the-network-interface-to-use).

PEFT 0.21.0 is now locked in both the core and server. Older PEFT versions imported
`LinearActivationQuantizedTensor`, which TorchAO 0.18 removed; that failed even ordinary
LoRA setup when TorchAO was installed. [PEFT 0.21.0 officially supports TorchAO 0.18](https://github.com/huggingface/peft/releases/tag/v0.21.0).
Both core dependency manifests require `peft>=0.21.0,<0.22.0`, with the tested exact
version in `uv.lock`. The server declares the same requirement directly so its existing
published v5 core revision also receives the fix through normal locked sync. No new
core publication or local editable override is needed for the server's PEFT update.
All unrelated package records, PyTorch/audio ranges, and backend sources are preserved.

With PEFT 0.21.0 installed by ordinary locked sync (Python 3.13.15, PyTorch 2.15.0,
Transformers 5.12.1), the full core suite passed: 176 tests, including the training/export/
inference and LoRA end-to-end path, with 3 accelerator-specific skips. Ruff lint/format,
lock consistency and the native CPU-extra sync plan passed. The server environment also
loaded a real saved tiny-model adapter on CPU and MPS, produced finite outputs that
differed from the base model, reused cached adapters exactly, and restored the base output
after disabling the adapter. Sampling and adapter operations were real; the codec boundary
was substituted. Released-model speech quality and full-scale adapter training were not
evaluated.

Ruff lint/format, `git diff --check`, `uv lock --check --offline`, and the locked macOS CPU sync dry-run passed. Unrelated package pins were retained; the v5 dependency changes record the Gradio 6 minimum and the PEFT compatibility requirement. CLI help, wheel packaging, MPS sampling and browser checks described above passed with the installed stack.

The initial sandbox run could not allocate PyTorch shared memory; tests requiring model construction were subsequently run outside that restriction. No released v5 model or codec was downloaded, and pretrained speech quality, full-scale training, GPU quantization and non-macOS execution were not evaluated.

## 2026-12-03 — Upstream update preservation rules

`AGENTS.md` defines the fork's required contracts for future upstream updates: inference without SilentCipher, uv-based installation and execution, Python 3.13, the dependency ranges below, and the existing DACVAE mono decoder passthrough. Keep these rules when reconciling upstream changes; a new upstream dependency pin alone does not establish compatibility for this fork. The English and Japanese READMEs describe current setup and usage; implementation history and verification limits belong here or in `CHANGELOG.md`.

## 2026-12-03 — Latest compatible PyTorch audio stack

The macOS lock now selects PyTorch 2.15.0, TorchAudio 2.11.1, TorchCodec 1.0.0, and TorchAO 0.18.0. Dependency ranges are `torch>=2.11.0,<2.16.0`, `torchaudio>=2.11.0,<2.12.0`, `torchcodec>=1.0.0,<1.1.0`, and optional `torchao>=0.18.0,<0.19.0`. [TorchAudio 2.11 uses PyTorch's stable ABI](https://docs.pytorch.org/audio/stable/installation.html), so matching torch/torchaudio minor versions is no longer required. [TorchCodec 1.0](https://github.com/meta-pytorch/torchcodec/releases/tag/v1.0.0) and [TorchAO 0.18](https://github.com/pytorch/ao/releases/tag/v0.18.0) also require PyTorch 2.11 or later. Bounds retain the currently evaluated release lines; uv.lock provides exact versions.

The existing backend indexes select PyTorch 2.15.0 for CPU/XPU, 2.11.0 for cu128, and 2.13.0 for ROCm 7.1. The XPU Triton range permits PyTorch to select its matching 3.9 release. ROCm PyTorch 2.13 requires `triton-rocm==3.7.1`; the old `pytorch-triton-rocm` package is removed to avoid competing providers of the `triton` namespace. TorchCodec is sourced from the CPU index on Linux/Windows because the project's audio I/O runs on CPU. GPU runtime packages in the universal lock are not installed on macOS. Unrelated package pins were retained; additional lock changes follow the updated backend dependency graphs.

The previous TorchCodec 0.10 could not load against this machine's FFmpeg 9.1; TorchCodec 1.0 supports FFmpeg 4–9. On macOS with Python 3.13.15, locked CPU-extra sync changed only the four packages above. Direct TorchAudio/TorchCodec and project WAV round trips and resampling passed with FFmpeg 9.1. Small randomly initialized project models passed RF/MeanFlow sampling, callbacks, and forward/backward computations on CPU and MPS. All five quantization configuration APIs constructed successfully; CPU INT8 inference and a safetensors serialization/reload round trip passed. Training and both Gradio modules imported, the uv CLI help command passed, and Ruff and `uv lock --check --offline` passed. TorchAO emitted upstream deprecation warnings under PyTorch 2.15 without failing these checks. Pretrained speech quality, full training, other quantization execution modes, and non-Mac GPU execution were not evaluated.

## 2026-12-03 — Upstream callbacks and training tokenizer

Integrated upstream `f01c08c` (PRs #56 and #57). `train.py`, `irodori_tts/rf.py`, and `irodori_tts/meanflow.py` match that revision. The inference runtime retains only the fork's SilentCipher removals relative to upstream. The DACVAE mono decoder passthrough and all dependency manifests, the lockfile, and Python 3.13 requirements remain unchanged.

The optional `step_callback(completed_steps, num_steps)` runs before each sampling step and once after the final step. Raising an exception aborts sampling and propagates through the runtime; callbacks describe the shared sampling loop for a batch. Training selects exported condition assets from the initial checkpoint, a non-LoRA resume checkpoint, or the LoRA base checkpoint, in that order. Legacy checkpoints without bundled assets retain the existing configuration path.

Validation used a freshly synchronized locked CPU environment with Python 3.13.15 and PyTorch 2.10.0. A temporary offline harness exercised both samplers with small randomly initialized project models, callback ordering, unchanged outputs, and cancellation. Runtime checks covered single and two-request batches, two candidates, both decode modes, and tail trimming on/off, with condition preparation and codec boundaries substituted; cancellation skipped decoding and released the inference lock. Training checks used temporary PT and safetensors exports to cover tokenizer selection, LoRA resumes, MeanFlow teachers, and legacy fallback. The CLI help, training and both Gradio imports, Ruff on all four changed Python files, and `uv lock --check --offline` passed. No pretrained speech generation, full training run, or MPS execution was performed for this update.

## 2026-11-11 — Upstream inference and Python 3.13

The upstream runtime routes single requests through `synthesize_batch`. `_finish_request` returns the decoded, optionally trimmed audio directly for each request. Keep this path free of SilentCipher and preserve the DACVAE mono passthrough described below.

SentencePiece 0.1.99 lacks CPython 3.13 wheels. Both dependency manifests require the 0.2 series, and the lockfile no longer includes dependency branches for Python below 3.13.

On macOS with Python 3.13.15, the locked CPU extra installed cleanly. MeanFlow CLI synthesis and two-request batching passed on CPU. The batch produced finite mono waveforms of the expected lengths and reported no watermark stage. The optional two-pass length check resynthesized audio with the RF v4.1-Small checkpoint on CPU and on MPS with the CPU codec. Ruff and the lockfile consistency check passed.

## 2026-10-23 — Inference without SilentCipher

`InferenceRuntime.__init__` previously constructed a SilentCipher model, and `synthesize` encoded every decoded candidate when that model was available. Removing both paths avoids model-loading overhead and the per-generation watermark stage across `infer.py`, `gradio_app.py`, and `gradio_app_voicedesign.py`.

The runtime now returns the codec output after its existing optional tail trimming. This change prevents adding a SilentCipher watermark to newly generated audio; it does not process existing audio files to remove watermarks.

The separate DACVAE decoder passthrough in `irodori_tts/codec.py` remains necessary for the checkpoint's mono decoding path. It already bypasses the codec watermark branch and must not be removed as unused watermark code.

The dependency update retained every remaining pinned package version and the existing lockfile format. Only SilentCipher and four packages no longer needed by the dependency graph were removed.

Validation used Python 3.12.14 and PyTorch 2.10.0 on CPU. A temporary smoke harness executed the actual runtime with model, tokenizer, sampler, reference-loading, and codec boundaries substituted. All 16 combinations of RF/MeanFlow, sequential/batch decoding, tail trimming on/off, and captions on/off passed. Checks covered two audio candidates, exact expected samples, output metadata, and the absence of watermark imports, messages, and timing stages. Ruff and `uv lock --check --offline` also passed.

No model checkpoints were downloaded. Real speech generation, audio quality, MPS execution, and wall-clock performance improvements were not measured.
