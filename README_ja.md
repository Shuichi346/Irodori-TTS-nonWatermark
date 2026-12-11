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

Flow Matchingベースの音声合成モデル **Irodori-TTS v5** の学習・推論コードです。モデル構造と学習設計は主に [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) に基づき、Rectified Flow Diffusion Transformer（RF-DiT）が [DACVAE](https://github.com/facebookresearch/dacvae) の連続潜在表現を生成し、コーデックで音声に復号します。

このフォークはPython 3.13とuvで動作します。CLI・統合Gradio UI・Python APIは、**SilentCipherモデルの読み込みやウォーターマーク付加処理なし**で音声を生成します。コーデックによる復号と、必要に応じた末尾のトリミング後に音声を返します。追加のフラグは不要です。既存の音声からウォーターマークを除去する機能はありません。

このコードは **v5チェックポイント専用**です。旧バージョンのチェックポイントは推論に使用できません。公開済みv4.1の重みは、v5のRF学習を開始する初期重みとして使用できます。

モデルの重み・音声サンプル: [Aratako/Irodori-TTS-v5-Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)。フォーク元: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)。

OpenAI互換APIには [Irodori-TTS-Server-nonWatermark](https://github.com/Shuichi346/Irodori-TTS-Server-nonWatermark) を使用します。サーバーのlockedセットアップで公開済みのv5 nonWatermark推論ライブラリを導入できます。セットアップ方法はサーバーのREADMEを参照してください。

## 主な機能

- 話者を説明するVoiceキャプションによる **Voice Design**、または1つ以上の参照音声による **ボイスクローニング**。
- 感情・速度・話し方を指定する独立した **Styleキャプション**。どちらの声の指定方法とも併用できます。
- **インラインタグ**: `[...]` 内の自由な英語の説明と、閉じタグを伴う7種類の範囲タグ `<whisper>`、`<emphasis>`、`<soft>`、`<fast>`、`<slow>`、`<stress>`、`<forceful>`。
- 既存音声とその書き起こしから **続きの音声を生成**。新たな部分だけを返します。
- **発話長の自動予測**と倍率・秒数の指定。1回で **最大60秒**を生成できます。
- 少ないステップで生成する **MeanFlow** チェックポイント。
- 全体のファインチューニング、**PEFT LoRA**、**Speaker Inversion**、分散学習。
- torchaoによる **INT8・INT4・FP8量子化**。
- CLI、統合Gradio UI、Pythonの単一・バッチAPI、Hugging Face Hubからの読み込み。
- 追加オプションなしのウォーターマーク非付加生成。

## モデル構造

テキスト・話者参照・Voiceキャプション・Styleキャプション・先行音声を条件として扱います。読み上げテキストとキャプションには別々のModernBERTバックボーンを使い、VoiceとStyleには個別のプロジェクターを用います。参照音声と先行音声はTransformerで符号化します。Joint-attention Diffusion Transformerが潜在表現を生成し、タグに対応したDuration Predictorが発話長を予測します。

公開モデルのコーデック [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) は、毎秒25フレーム・32次元の潜在表現を扱い、モノラル48 kHz音声に復号します。詳細は [docs/architecture.md](docs/architecture.md) を参照してください。

## インストール

Python **3.13以降**と [uv](https://docs.astral.sh/uv/getting-started/installation/) が必要です。このリポジトリはPython 3.13を選択します。TorchCodecの音声入出力にはFFmpegの共有ライブラリ（バージョン4〜9）が必要です。macOSでは `brew install ffmpeg` でインストールできます。

macOSのCPU/MPS環境:

```bash
git clone https://github.com/Shuichi346/Irodori-TTS-nonWatermark.git
cd Irodori-TTS-nonWatermark
uv sync --locked --python 3.13 --extra cpu
```

既存のチェックアウトでは、更新後に同じ同期コマンドを実行してください。

**LoRAの制限:** 現在のロックはPEFT 0.18.1とTorchAO 0.18.0の組み合わせで、LoRA処理が失敗します。このロックでは、LoRA学習と実行時のアダプター利用は未対応です。[検証結果と残る制限](NOTES.md#2026-12-11--v5-integration) を参照してください。

| パッケージ | 許容範囲 | macOSのロック済みバージョン |
| --- | --- | --- |
| PyTorch | `>=2.11.0,<2.16.0` | 2.15.0 |
| TorchAudio | `>=2.11.0,<2.12.0` | 2.11.1 |
| TorchCodec | `>=1.0.0,<1.1.0` | 1.0.0 |
| TorchAO（バックエンド用extra） | `>=0.18.0,<0.19.0` | 0.18.0 |

バックエンド用extraは、次のいずれか1つを選択します。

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

複数のバックエンド用extraは同時に指定できません。`cu128`・`rocm`・`xpu` はそれぞれ対応するPyTorchインデックスを使用します。`cpu` はLinux/WindowsではCPU用インデックス、macOSではPyPIを使用します。Linux/Windowsの音声入出力にはCPU用TorchCodecホイールを使用します。ROCmとXPUでは、PyTorchパッケージが要求するTritonのバージョンを解決します。ロックファイルはCPU/macOSとXPUにPyTorch 2.15.0、`cu128` に2.11.0、ROCm 7.1に2.13.0を選択しています。

Ruffを使う場合は同期時に `--extra dev` を追加してください。バックエンドの選択後は **`uv run --no-sync`** で実行し、その環境を維持します。

## クイックスタート

### macOSで最初のWAVを生成

キャプションから声を指定して生成します。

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

Apple SiliconでMPSを利用できる場合は `--model-device mps` に変更し、`--codec-device cpu` は維持してください。

`--hf-checkpoint` は `model.safetensors` とトークナイザーを取得します。初回はコーデックも取得します（`weights.pth`、既定の取得先は `Aratako/Semantic-DACVAE-Japanese-32dim`）。いずれもHugging Faceのキャッシュに保存されます。SilentCipherモデルは取得しません。発話長は自動予測されます。

### Gradio Web UI

```bash
uv run --no-sync python gradio_app.py --server-name 127.0.0.1 --server-port 7860
```

[localhost:7860](http://localhost:7860) を開いてください。統合UIでVoice Design・ボイスクローニング・Styleキャプション・タグ候補・継続生成・LoRA・Speaker Inversionを利用できます。初期モデルは `Aratako/Irodori-TTS-v5-Small` です。`--checkpoint` でHubのリポジトリやローカルファイルを選べます。Apple Siliconではモデルを `mps`、コーデックを `cpu` に設定するか、両方を `cpu` に設定してください。

## 推論

制御方法は [docs/inference.md](docs/inference.md)、全オプションは [docs/parameters.md](docs/parameters.md) を参照してください。

### 声と話し方

1リクエストで声の指定元を **最大1つ**選びます。

| 指定元 | CLIオプション |
| --- | --- |
| 説明文 | `--voice-caption "..."` |
| 参照音声 | `--ref-wav file.wav` または `--ref-wavs a.wav b.wav` |
| 保存済みの参照潜在表現 | `--ref-latent file.pt` または `--ref-latents a.pt b.pt` |
| Speaker Inversion埋め込み | `--ref-embed file.speaker.safetensors` |
| 声を限定しない | 声の指定オプションを省略 |

どの指定元にも `--style-caption` を追加できます。Voiceキャプションには変わらない声質を、Styleキャプションには今回の話し方を記述します。どちらも日本語・英語で書けます。

ボイスクローニングの例:

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --model-device cpu --codec-device cpu \
  --text "こんにちは。参照音声の声で話します。" \
  --ref-wav path/to/reference.wav \
  --style-caption "穏やかな会話調" \
  --output-wav outputs/clone.wav
```

同じ話者の、ノイズの少ない音声を使用してください。複数のクリップは個別に符号化され、指定順で連結されます。合計はチェックポイントの参照上限までです（公開モデルは120秒）。

### タグとガイダンス

`[calm, measured narration]` は話し方、`[soft breathy giggle]` は発声イベントの例です。日本語音声でもタグは英語で記述します。範囲タグには閉じタグが必要です（例: `<whisper>ここだけの話です。</whisper>`）。表情のある音声には冒頭の話し方タグと、音を入れたい位置のイベントタグが役立ちます。[タグの例](docs/tag_examples.md) と [頻出タグ](docs/tags.csv) を参照してください。

RFのガイダンスはテキスト（`--cfg-scale-text`、既定3）、参照音声（`--cfg-scale-speaker`、5）、Voice（`--cfg-scale-voice`、3）、Style（`--cfg-scale-style`、5）、タグ（`--cfg-scale-tag`、5）で独立しています。シードを固定し、1項目ずつ調整してください。RFの既定ステップ数は40です。

### 継続生成

既存音声とその書き起こしを指定します。`--text` は続きとして話す内容だけにし、出力には新たな音声だけが含まれます。

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v5-Small \
  --model-device cpu --codec-device cpu \
  --original-text "元の音声で読み上げている文章です。" \
  --continuation-wav path/to/original.wav \
  --text "これはその続きとして生成する文章です。" \
  --output-wav outputs/continuation.wav
```

2つのテキストは指定したまま連結されます。先行音声と話者参照は別の条件です。既存音声と新たな音声は60秒の枠を共有します。収まらない場合は先行音声の古い部分を切り詰めますが、その書き起こしは保持します。継続生成部分は最大59秒です。

### 発話長と複数候補

`--seconds` を省略するとDuration Predictorが発話長を予測します。`--duration-scale` は予測値の倍率で、1より大きい値では時間に余裕を持たせます。`--seconds` は長さを直接指定し、`--max-seconds` は生成上限を下げます。`--predict-seconds` は予定秒数を表示し、サンプリングや復号を行わず終了します。末尾のトリミングにより保存音声が短くなることがあります。

`--num-candidates 4` は1バッチで4候補を生成し、`sample_001.wav` から `sample_004.wav` に保存します。再現性のために `--seed` を指定できます。

### MeanFlow・ローカルチェックポイント・LoRA

[Irodori-TTS-v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) の既定ステップ数は4です。参照音声・Styleキャプション・タグ・継続生成・発話長制御に対応しますが、エクスポート済みMeanFlowチェックポイントでは **Voiceキャプションを使用できません**。ガイダンスは重みに蒸留されているため、ガイダンスやRFサンプラーのオプションは効果を持ちません。ステップ数は `--num-steps` で変更できます。

ローカルの重みには `--hf-checkpoint` の代わりに `--checkpoint path/to/model.safetensors` または `.pt` ファイルを指定します。`--lora-adapter path/to/adapter_dir` はマージせずにLoRAアダプターを適用します。量子化済みの重みも同様に読み込めます。`--hf-checkpoint owner/repo/subfolder` でサブフォルダーの版を選べます。公開版: [Irodori-TTS-v5-Small-Quantized](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized)。

### Python APIとバッチ処理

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

バッチではサンプラー・ガイダンス・アダプター・条件の有無などの設定を共有する必要があります。互換性がある場合、テキスト・キャプションの内容・参照ファイル・発話長・シード・候補数は変えられます。`batch_compatibility_key` でまとめるリクエストを判定できます。結果は入力順で返り、`result.audios` に全候補が入ります。両方の合成メソッドで進捗通知の `step_callback(done, total)` を利用でき、例外を送出すると生成を中止します。`get_cached_runtime` と `clear_cached_runtime` は共有ランタイムを管理します。

公開APIは `irodori_tts.inference_runtime` からインポートします。v5では `voice_caption` と `style_caption` を使います。外部の呼び出し元は旧リクエスト形式ではなく、現在の `RuntimeKey` と `SamplingRequest` のフィールドに対応させてください。

## 学習と量子化

データ準備・学習レシピ・コマンドは [docs/training.md](docs/training.md)、設定項目は [docs/parameters.md](docs/parameters.md) を参照してください。LoRA学習とアダプターの読み込みには、[インストール](#インストール) に記載した依存関係の制限があります。

1. `prepare_manifest.py` でデータセットをDACVAE潜在表現とJSONLマニフェストに変換します。各行には書き起こしが必要です。Voice・Styleキャプションのリストは任意です。話者IDがあると参照条件を使って学習できます。
2. `configs/train_v5_small.yaml` でRFモデルを学習します。最初から学習するか、公開済みv4.1の重みを初期値にできます。
3. `configs/train_v5_small_duration.yaml` でフローモデルを固定し、Duration Predictorを学習します。
4. 必要に応じて `configs/train_v5_small_meanflow.yaml` で少ステップモデルに蒸留します。

| 方法 | 設定例 | 出力 |
| --- | --- | --- |
| 全体のファインチューニング | `configs/train_v5_small.yaml`、続いて発話長学習 | チェックポイント |
| LoRA | `configs/train_v5_small_lora.yaml` | アダプターディレクトリ |
| Speaker Inversion | `configs/train_v5_small_speaker_inversion.yaml` | `.speaker.safetensors` 埋め込み |

学習の入口は `train.py` です。分散学習には `uv run --no-sync torchrun` を使用します。`convert_checkpoint_to_safetensors.py` で学習チェックポイントのエクスポートやアダプターのマージを行い、`quantize_checkpoint.py` でtorchaoの量子化版を作成します。各スクリプトに `--help` があります。

## ドキュメントと開発

コア実装は `irodori_tts/`、学習モジュールは `irodori_tts/training/`、レシピは `configs/`、ネットワーク不要の小型モデルテストは `tests/` にあります。[入力作成スキル](skills/irodori-tts/SKILL.md) には、エージェント向けのタグ・キャプション・参照音声の選び方を記載しています。

```bash
uv run --no-sync python -m unittest discover -s tests
uv run --no-sync ruff check .
```

## ライセンスと謝辞

コード: [MIT](LICENSE)。重みのライセンスは各モデルカードを参照してください。[Echo-TTS](https://jordandarefsky.com/blog/2025/echo/)、[dots.tts](https://github.com/studio-dots-ai/dots.tts)、[DACVAE](https://github.com/facebookresearch/dacvae) に基づいています。上流モデルの作者・貢献者は [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS) を参照してください。
