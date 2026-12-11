<table>
  <thead>
    <tr>
      <th style="text-align:center"><a href="README_ja.md">日本語</a></th>
      <th style="text-align:center"><a href="README.md">English</a></th>
    </tr>
  </thead>
</table>

# Irodori-TTS-nonWatermark

[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Training and inference code for **Irodori-TTS v5**, a Flow Matching-based text-to-speech model. Its architecture and training design largely follow [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/): a Rectified Flow Diffusion Transformer (RF-DiT) generates continuous [DACVAE](https://github.com/facebookresearch/dacvae) latents, which a codec decodes into audio.

This fork runs with Python 3.13 and uv. The CLI, unified Gradio UI and Python API generate audio **without SilentCipher model loading or watermark post-processing**. They return the codec output after optional tail trimming; no additional flag is needed. This project does not remove watermarks from existing audio.

This code supports **v5 checkpoints only**. Earlier checkpoints cannot be used for inference. Published v4.1 weights can be used as the starting weights of v5 RF training.

Model weights and samples: [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small). Upstream: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS).

For an OpenAI-compatible API, see [Irodori-TTS-Server-nonWatermark](https://github.com/Shuichi346/Irodori-TTS-Server-nonWatermark). Its locked setup installs the published v5 nonWatermark inference library; follow the server README for setup.

## Features

- **Voice design** from a Voice caption describing the speaker, or **voice cloning** from one or more reference clips.
- A separate **Style caption** for emotion, pace and delivery, usable with either voice source.
- **Inline tags**: free-form English descriptions in `[...]`, and the seven scoped tags `<whisper>`, `<emphasis>`, `<soft>`, `<fast>`, `<slow>`, `<stress>` and `<forceful>`, each with a closing tag.
- **Continuation** from existing audio and its transcript, returning only the new audio.
- **Automatic duration prediction**, adjustable by scale or an explicit duration, with up to **60 seconds** in one pass.
- **MeanFlow** checkpoints for generation in a few sampling steps.
- Full fine-tuning, **PEFT LoRA**, **Speaker Inversion**, and distributed training.
- **INT8, INT4 and FP8 quantization** through torchao.
- CLI, unified Gradio UI, Python single-request and batch APIs, and Hugging Face Hub loading.
- Watermark-free generation without an extra option.

## Model

The model conditions on text, a speaker reference, a Voice caption, a Style caption and preceding audio. Separate ModernBERT backbones encode reading text and captions; Voice and Style captions have separate projectors. Transformers encode the reference and preceding audio. A joint-attention Diffusion Transformer generates latents, and a tag-aware Duration Predictor estimates their length.

The released codec, [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim), represents audio with 32-dimensional latents at 25 frames per second and decodes to mono 48 kHz audio. See [docs/architecture.md](docs/architecture.md).

## Installation

Requires Python **3.13 or later** and [uv](https://docs.astral.sh/uv/getting-started/installation/). The repository selects Python 3.13. TorchCodec audio I/O requires FFmpeg shared libraries, versions 4–9; on macOS install them with `brew install ffmpeg`.

For macOS CPU/MPS:

```bash
git clone https://github.com/Shuichi346/Irodori-TTS-nonWatermark.git
cd Irodori-TTS-nonWatermark
uv sync --locked --python 3.13 --extra cpu
```

For an existing checkout, run the same sync command after updating.

**LoRA limitation:** the current lock selects PEFT 0.18.1 with TorchAO 0.18.0, a combination that fails LoRA operations. LoRA training and runtime adapters remain unavailable with this lock; see [verification and remaining limits](NOTES.md#2026-12-11--v5-integration).

| Package | Allowed range | Locked macOS version |
| --- | --- | --- |
| PyTorch | `>=2.11.0,<2.16.0` | 2.15.0 |
| TorchAudio | `>=2.11.0,<2.12.0` | 2.11.1 |
| TorchCodec | `>=1.0.0,<1.1.0` | 1.0.0 |
| TorchAO (backend extras) | `>=0.18.0,<0.19.0` | 0.18.0 |

Select exactly one backend extra:

```bash
# NVIDIA CUDA 12.8 on Linux/Windows
uv sync --locked --python 3.13 --extra cu128

# AMD ROCm on Linux/WSL
uv sync --locked --python 3.13 --extra rocm

# Intel XPU on Linux/Windows
uv sync --locked --python 3.13 --extra xpu

# CPU-only, or macOS CPU/MPS via PyPI
uv sync --locked --python 3.13 --extra cpu
```

The extras are mutually exclusive. `cu128`, `rocm` and `xpu` use their respective PyTorch indexes; `cpu` uses the CPU index on Linux/Windows and PyPI on macOS. Audio I/O uses CPU TorchCodec wheels on Linux/Windows. ROCm and XPU resolve the Triton versions required by their PyTorch packages. The lock selects PyTorch 2.15.0 for CPU/macOS and XPU, 2.11.0 for `cu128`, and 2.13.0 for ROCm 7.1.

Add `--extra dev` when syncing to install Ruff. After selecting a backend, use **`uv run --no-sync`** so execution keeps that environment.

## Quick start

### First WAV on macOS

Generate a voice from a caption:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --model-device cpu \
  --codec-device cpu \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --voice-caption "落ち着いた低めの声の男性" \
  --style-caption "穏やかに、ゆっくりと話す" \
  --output-wav outputs/sample.wav
```

On Apple Silicon, use `--model-device mps` when MPS is available and keep `--codec-device cpu`.

`--hf-checkpoint` downloads `model.safetensors` and its tokenizer. The first run also downloads the codec (`weights.pth`, by default from `Aratako/Semantic-DACVAE-Japanese-32dim`). These files use the Hugging Face cache. No SilentCipher model is downloaded. Output length is predicted automatically.

### Gradio web UI

```bash
uv run --no-sync python gradio_app.py --server-name 127.0.0.1 --server-port 7860
```

Open [localhost:7860](http://localhost:7860). The unified UI provides voice design and cloning, Style captions, tag suggestions, continuation, LoRA and Speaker Inversion. It defaults to `Aratako/Irodori-TTS-v5-Small`; `--checkpoint` selects a Hub repository or local file. Select model `mps` and codec `cpu` for Apple Silicon, or `cpu` for both.

## Inference

See [docs/inference.md](docs/inference.md) for control guidance and [docs/parameters.md](docs/parameters.md) for every option.

### Voice and style

A request chooses **at most one** voice source:

| Source | CLI option |
| --- | --- |
| Description | `--voice-caption "..."` |
| Reference audio | `--ref-wav file.wav` or `--ref-wavs a.wav b.wav` |
| Stored reference latents | `--ref-latent file.pt` or `--ref-latents a.pt b.pt` |
| Speaker Inversion embedding | `--ref-embed file.speaker.safetensors` |
| Unconstrained voice | Omit all voice-source options |

Add `--style-caption` to any source. Voice captions describe stable voice properties; Style captions describe the performance. Both can be written in Japanese or English.

For voice cloning:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --model-device cpu --codec-device cpu \
  --text "こんにちは。参照音声の声で話します。" \
  --ref-wav path/to/reference.wav \
  --style-caption "穏やかな会話調" \
  --output-wav outputs/clone.wav
```

Use clean clips from the same speaker. Multiple clips are encoded separately and concatenated in order, up to the checkpoint's reference limit (120 seconds for the released model).

### Tags and guidance

Tags such as `[calm, measured narration]` describe delivery; `[soft breathy giggle]` describes a vocal event. Write tags in English even for Japanese speech. Scoped tags need closing tags, for example `<whisper>ここだけの話です。</whisper>`. Expressive output benefits from a delivery tag at the start and event tags where sounds belong. See [tag examples](docs/tag_examples.md) and [frequent tags](docs/tags.csv).

RF guidance is separate for text (`--cfg-scale-text`, default 3), reference audio (`--cfg-scale-speaker`, 5), Voice (`--cfg-scale-voice`, 3), Style (`--cfg-scale-style`, 5) and tags (`--cfg-scale-tag`, 5). Adjust one scale at a time with a fixed seed. RF defaults to 40 steps.

### Continuation

Provide existing audio and its transcript. `--text` contains only the next words; output contains only the new audio.

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --model-device cpu --codec-device cpu \
  --original-text "元の音声で読み上げている文章です。" \
  --continuation-wav path/to/original.wav \
  --text "これはその続きとして生成する文章です。" \
  --output-wav outputs/continuation.wav
```

The transcripts are joined as supplied. Preceding audio is separate from a speaker reference. Existing and new audio share the 60-second window; older preceding audio is cropped when necessary, while its transcript is kept. A continuation is at most 59 seconds.

### Duration and candidates

Without `--seconds`, the Duration Predictor estimates length. `--duration-scale` multiplies its estimate; values above 1 give more time. `--seconds` sets a duration directly, and `--max-seconds` lowers the generation bound. `--predict-seconds` prints the planned duration and exits without sampling or decoding. Tail trimming can make the saved audio shorter.

`--num-candidates 4` generates four candidates in one batch, saved as `sample_001.wav` through `sample_004.wav`. Use `--seed` for reproducibility.

### MeanFlow, local checkpoints and LoRA

[Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) defaults to 4 sampling steps. It supports reference audio, Style captions, tags, continuation and duration control, but exported MeanFlow checkpoints **do not accept a Voice caption**. Guidance and RF sampler options have no effect because guidance is distilled into the weights. Change steps with `--num-steps`.

Use `--checkpoint path/to/model.safetensors` or a `.pt` file instead of `--hf-checkpoint` for local weights. `--lora-adapter path/to/adapter_dir` applies a LoRA adapter without merging it. Quantized weights load the same way; `--hf-checkpoint owner/repo/subfolder` chooses a variant in a subfolder. Published variants: [Irodori-TTS-v5-Small-Quantized](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized).

### Python API and batching

```python
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    download_hf_checkpoint,
    save_wav,
)

checkpoint = download_hf_checkpoint("Aratako/Irodori-TTS-v5-Small")
runtime = InferenceRuntime.from_key(
    RuntimeKey(
        checkpoint=checkpoint,
        model_device=default_runtime_device(),
        codec_device="cpu",
    )
)
request = SamplingRequest(text="こんにちは。", voice_caption="落ち着いた低めの声の男性")
seconds = runtime.predict_seconds(request)
result = runtime.synthesize(request)
save_wav("outputs/api.wav", result.audio, result.sample_rate)

results = runtime.synthesize_batch([
    SamplingRequest(text="おはようございます。", voice_caption="低めの声の男性", seed=10),
    SamplingRequest(text="こんばんは。", voice_caption="低めの声の男性", seed=11),
])
for index, result in enumerate(results):
    save_wav(f"outputs/batch_{index}.wav", result.audio, result.sample_rate)
```

Batch requests must share sampler, guidance, adapter and condition-presence settings; text, caption contents, reference files, duration, seed and candidate count may differ when compatible. `batch_compatibility_key` helps group requests. Results preserve request order, and `result.audios` contains every candidate. Both synthesis methods accept `step_callback(done, total)` for progress; raising an exception cancels generation. `get_cached_runtime` and `clear_cached_runtime` manage a shared runtime.

The public API is imported from `irodori_tts.inference_runtime`. v5 uses `voice_caption` and `style_caption`; external callers must use the current `RuntimeKey` and `SamplingRequest` fields rather than earlier request schemas.

## Training and quantization

See [docs/training.md](docs/training.md) for dataset preparation, recipes and commands, and [docs/parameters.md](docs/parameters.md) for configuration fields. LoRA training and adapter loading are subject to the dependency limitation under [Installation](#installation).

1. `prepare_manifest.py` encodes a dataset into DACVAE latents and a JSONL manifest. Each row needs a transcript; Voice and Style caption lists are optional, and speaker identifiers enable reference conditioning.
2. `configs/train_v5_small.yaml` trains the RF model, from scratch or initialized from published v4.1 weights.
3. `configs/train_v5_small_duration.yaml` trains the Duration Predictor with the flow model frozen.
4. `configs/train_v5_small_meanflow.yaml` optionally distills a few-step model.

| Method | Example config | Output |
| --- | --- | --- |
| Full fine-tuning | `configs/train_v5_small.yaml`, then duration training | Checkpoint |
| LoRA | `configs/train_v5_small_lora.yaml` | Adapter directory |
| Speaker Inversion | `configs/train_v5_small_speaker_inversion.yaml` | `.speaker.safetensors` embedding |

`train.py` is the training entry point; distributed training uses `uv run --no-sync torchrun`. `convert_checkpoint_to_safetensors.py` exports a training checkpoint or merges an adapter. `quantize_checkpoint.py` creates torchao quantized variants. Each script provides `--help`.

## Documentation and development

Core code lives in `irodori_tts/`, training modules in `irodori_tts/training/`, recipes in `configs/`, and offline tiny-model tests in `tests/`. The [input-writing skill](skills/irodori-tts/SKILL.md) explains tags, captions and reference choices for agents.

```bash
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync ruff check .
```

## License and acknowledgments

Code: [MIT](LICENSE). See each model card for the weights' license. This project builds on [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/), [dots.tts](https://github.com/studio-dots-ai/dots.tts), and [DACVAE](https://github.com/facebookresearch/dacvae). Upstream model authors and contributors are credited in [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS).
