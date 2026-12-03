<table>
  <thead>
    <tr>
      <th style="text-align:center"><a href="README_ja.md">日本語</a></th>
      <th style="text-align:center"><a href="README.md">English</a></th>
    </tr>
  </thead>
</table>

# Irodori-TTS-nonWatermark

[![Model](https://img.shields.io/badge/Model-HuggingFace-yellow)](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)
[![Demo](https://img.shields.io/badge/Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/Aratako/Irodori-TTS-v4.1-Small-Demo)
[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-green.svg)](LICENSE)

Flow Matchingベースの音声合成モデル **Irodori-TTS** の学習・推論コードです。モデル構造と学習設計は主に [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) に基づき、[DACVAE](https://github.com/facebookresearch/dacvae) の連続潜在表現を生成対象にしています。

このフォークでは、Python 3.13とuvで日本語の音声合成と学習を行えます。CLIと2つのGradioアプリは、SilentCipherのウォーターマークを付加せずに音声を生成します。コーデックによる復号と必要に応じた末尾のトリミング後に音声を返し、追加のフラグは不要です。既存の音声ファイルからウォーターマークを除去する機能はありません。

OpenAI互換の推論APIサーバーは [Irodori-TTS-Server-nonWatermark](https://github.com/Shuichi346/Irodori-TTS-Server-nonWatermark) を参照してください。

フォーク元: [Aratako/Irodori-TTS](https://github.com/Aratako/Irodori-TTS)。

> [!IMPORTANT]
> `main` はMeanFlowを含む **v4/v4.1** のコードに対応しています。
> 公開済みのv2/v3ベースモデルとVoiceDesignのチェックポイントも推論に利用できます。
> 各バージョン固有の学習・前処理には、対応する `v3`、`v2`、`v1` タグを使用してください。
> v1のチェックポイント・前処理はv2/v3/v4と互換性がありません。

モデルの重みと音声サンプルは [Irodori-TTS-v4.1-Smallのモデルカード](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) を参照してください。

## 主な機能

- **Flow Matching TTS**: 連続DACVAE潜在表現を扱うRectified Flow Diffusion Transformer（RF-DiT）
- **ボイスクローニング**: 参照音声からのゼロショット音声クローン
- **マルチモーダルVoice Design**: v4-Smallではテキスト・参照音声・キャプションを組み合わせ、話者の声質と話し方・感情を制御
- **長い参照音声**: 1つ以上の参照クリップを、チェックポイントの上限である合計120秒まで連結
- **絵文字によるスタイル制御**: 対応するチェックポイントでは、入力テキスト内の絵文字で話し方や非言語的な発声を調整
- **発話長の自動予測**: v4-Smallでは `--seconds` を手動指定せずに出力時間を推定
- **ウォーターマークなしの生成**: SilentCipherモデルの読み込みやウォーターマーク付加処理なし
- **マルチGPU学習**: `uv run --no-sync torchrun` による分散学習、勾配累積、混合精度（bf16）、W&Bログに対応
- **PEFT LoRAによるファインチューニング**: 公開済みチェックポイントを少ない学習パラメーターで調整
- **Speaker Inversion**: ベースモデルを固定し、対象話者に再利用できる話者埋め込みトークンを学習
- **柔軟な推論**: CLI、Gradio Web UI、HuggingFace Hubのチェックポイントに対応

## モデル構造

**Irodori-TTS-v4.1-Small** は、ベースモデルとVoiceDesignの機能を1つのチェックポイントで提供します。テキスト・参照音声・キャプションの3系統の条件付けに対応しています。公開済みのv2/v3チェックポイントも推論に利用できます。

v4-Smallは次の要素で構成されています。

1. **共有テキスト・キャプションエンコーダー**: ファインチューニング済みのModernBERTバックボーンで読み上げテキストとキャプションを処理
2. **参照潜在表現エンコーダー**: パッチ化した参照音声の潜在表現を、話者の声質を指定する条件として符号化。v4-Smallでは合計120秒までの参照音声に対応
3. **条件プロジェクター**: 共有エンコーダーの状態を、テキスト用・キャプション用の条件空間へ個別に変換
4. **Diffusion Transformer**: Low-Rank AdaLN（時刻条件付き適応層正規化）、half-RoPE、SwiGLU MLPを備えたJoint-attention DiTブロック
5. **発話長予測器**: 出力時間を自動推定する予測器を内蔵

音声は、チェックポイントに設定されたコーデックを通じて連続した潜在表現として扱います。公開済みのv2/v3/v4チェックポイントでは、32次元の [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) コーデックで48kHzの波形を再構成します。

## インストール

このフォークにはPython 3.13以降と [uv](https://docs.astral.sh/uv/getting-started/installation/) が必要です。TorchCodecの音声入出力にはFFmpegの共有ライブラリ（バージョン4〜9）が必要です。macOSでは `brew install ffmpeg` でインストールできます。

macOSのCPU/MPS環境では、次のコマンドでインストールします。

```bash
git clone https://github.com/Shuichi346/Irodori-TTS-nonWatermark.git
cd Irodori-TTS-nonWatermark
uv sync --locked --python 3.13 --extra cpu
```

既にこのフォークを取得している場合は、更新後にリポジトリのルートで同じ同期コマンドを実行してください。

依存関係の許容範囲は次のとおりです。`uv sync --locked` では、`uv.lock` に固定されたバージョンをインストールします。

| パッケージ | 許容範囲 | macOSでの固定バージョン |
| --- | --- | --- |
| PyTorch | `>=2.11.0,<2.16.0` | 2.15.0 |
| TorchAudio | `>=2.11.0,<2.12.0` | 2.11.1 |
| TorchCodec | `>=1.0.0,<1.1.0` | 1.0.0 |
| TorchAO（バックエンド用extra） | `>=0.18.0,<0.19.0` | 0.18.0 |

[TorchAudio 2.11](https://docs.pytorch.org/audio/stable/installation.html) は安定したABIを使用し、PyTorch 2.11以降に対応しています。[TorchCodec 1.0](https://github.com/meta-pytorch/torchcodec/releases/tag/v1.0.0) と [TorchAO 0.18](https://github.com/pytorch/ao/releases/tag/v0.18.0) もPyTorch 2.11以降に対応しています。

PyTorchのバックエンドを明示的に選ぶ場合は、次のいずれかのextraを指定します。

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

PyTorchのバックエンド用extraは同時に複数指定できません。`cu128` はPyTorchのCUDA 12.8インデックス、`rocm` はLinux向けのPyTorch ROCmインデックス、`xpu` はLinux/Windows向けのPyTorch XPUインデックスを使用します。`cpu` はLinux/WindowsではCPU用PyTorchインデックス、macOSでは標準のPyPIホイールを使用します。

バックエンド用extraを指定して同期した後は、以下のコマンドを `uv run --no-sync ...` で実行してください。選択したバックエンドを外して環境が再同期されるのを防げます。

ロックファイルでは、CPU/macOSとXPUにPyTorch 2.15.0、`cu128` に2.11.0、ROCm 7.1に2.13.0を選択しています。Linux/Windowsの音声入出力にはCPU用TorchCodecホイールを使用します。ROCmとXPUでは、PyTorchパッケージが要求するTritonのバージョンを使用します。

## クイックスタート

### macOSで最初のWAVを生成

MeanFlowチェックポイントを使用し、テキストだけから短いWAVを生成します。

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small-MF \
  --model-device cpu \
  --codec-device cpu \
  --text "こんにちは。これは音声合成のテストです。" \
  --no-ref \
  --seconds 2 \
  --output-wav outputs/sample.wav
```

MPSを利用できるApple Silicon環境では、`--model-device` を `mps` に変更し、`--codec-device` は `cpu` のままにしてください。

### 基本的な推論

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample.wav
```

### Gradio Web UI

参照音声を使うボイスクローニングとSpeaker Inversionには、次のアプリを使用します。

```bash
uv run --no-sync python gradio_app.py --server-name 0.0.0.0 --server-port 7860
```

`http://localhost:7860` を開いてください。

キャプションと参照音声によるVoiceDesignには、次のアプリを使用します。

```bash
uv run --no-sync python gradio_app_voicedesign.py --server-name 0.0.0.0 --server-port 7861
```

`http://localhost:7861` を開いてください。どちらのUIも、初期モデルは `Aratako/Irodori-TTS-v4.1-Small` です。公開されている [v4.1-Smallデモ](https://huggingface.co/spaces/Aratako/Irodori-TTS-v4.1-Small-Demo) もキャプションと参照音声による条件付けに対応しています。

## 推論

### ローカルのチェックポイント

ローカルのチェックポイント（`.pt` または `.safetensors`）も利用できます。

```bash
uv run --no-sync python infer.py \
  --checkpoint outputs/checkpoint_final.safetensors \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample.wav
```

### 参照音声なしの推論

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --no-ref \
  --output-wav outputs/sample.wav
```

### VoiceDesign

v4-Smallはキャプションによる条件付けに対応しています。`--no-ref` を指定するとキャプションだけで実行できます。参照音声とキャプションを組み合わせる場合は、`--ref-wav`、`--ref-wavs`、`--ref-latent`、`--ref-latents`、`--ref-embed` のいずれかを指定してください。

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --caption "落ち着いた、近い距離感の女性話者" \
  --no-ref \
  --output-wav outputs/sample_voice_design.wav
```

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "あははっ🤭、それ本当に言ってるの？…😮‍💨まぁ、君らしいけどね。" \
  --caption "余裕のある大人の男性。親しい相手に対して、くだけた雰囲気で呆れながらも楽しそうに話している。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_voice_design_ref_caption.wav
```

`Aratako/Irodori-TTS-500M-v2-VoiceDesign` も利用できます。このチェックポイントはキャプション専用で、話者・参照音声による条件付けは使用しません。

### 複数の参照クリップ

長い参照音声に対応するチェックポイントでは、複数の参照クリップを指定順に連結できます。

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "複数の参照音声を使って合成します。" \
  --caption "落ち着いた自然な声" \
  --ref-wavs ref_01.wav ref_02.wav ref_03.wav \
  --output-wav outputs/sample_long_reference.wav
```

各波形を個別に符号化してから、潜在表現を連結します。連結した参照音声は、チェックポイントの最大参照時間に合わせて切り詰めます。事前計算した潜在表現のファイルには、同じ方法で `--ref-latents` を使用できます。

v4-Smallで長い参照音声を使う場合は、同じ話者のノイズが少ない短いクリップを複数用意することを推奨します。学習と話者類似度の評価は、短い発話を連結した構成で行われています。評価では、合計約30秒の参照音声で改善の大部分が得られました。途切れのない長時間録音も入力できますが、その形式での効果は評価されておらず、結果が異なる場合があります。

Gradioでは参照クリップを使用したい順にアップロードしてください。生成前に並べ替えることもできます。

### LoRAアダプター

LoRAアダプターのディレクトリは、ベースモデルに結合したチェックポイントを書き出さずに推論時に動的に読み込めます。

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/base_model.safetensors \
  --lora-adapter outputs/irodori_tts_lora/checkpoint_final \
  --text "こんにちは、私はAIです。これはLoRA推論のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_lora.wav
```

### Speaker Inversion

Speaker Inversionの埋め込みチェックポイントは、その埋め込みの学習に使用したベースモデルと組み合わせて使用します。埋め込みは `--ref-embed` で指定してください。`--ref-wav`、`--ref-latent`、`--no-ref` とは同時に指定できません。

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --ref-embed outputs/speaker_inversion/name/checkpoint_final.speaker.safetensors \
  --text "こんにちは、私はAIです。これはSpeaker Inversion推論のテストです。" \
  --output-wav outputs/sample_speaker_inversion.wav
```

### 出力時間

v4-Smallは推論時に発話長を予測します。`--seconds` を省略すると、入力テキストと有効な条件から出力時間を推定し、その長さの音声を生成します。`--duration-scale` で予測時間を倍率指定できます（`>1` で長く、`<1` で短くなります）。時間を直接指定する場合は `--seconds` を使用してください。

v2チェックポイントは固定長30秒の出力を対象として学習されています。現在のコードでも利用でき、`--seconds` の手動指定も可能ですが、既定とは異なる時間を指定すると品質が低下する場合があります。自動予測や倍率による時間制御にはv4-Smallを推奨します。

### Sway Sampling

実験的に推論を高速化したい場合は、Sway Samplingと少ないEulerステップ数を組み合わせられます。

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --num-steps 6 \
  --t-schedule-mode sway \
  --sway-coeff -1.0 \
  --output-wav outputs/sample_sway.wav
```

### バッチ推論と進捗コールバック

Python APIの `InferenceRuntime.synthesize_batch` では、条件が適合する複数のリクエストをまとめて処理できます。`synthesize` と `synthesize_batch` は、進捗通知と中断のための任意引数 `step_callback(completed_steps, num_steps)` に対応しています。コールバックは各サンプリングステップの前と最終ステップの後に1回ずつ呼ばれ、例外を送出するとサンプリングを中断します。バッチの場合、進捗はバッチ全体で共有するサンプリングループを表します。

### 推論オプションの詳細

調整方法や各オプションの詳しい説明は [パラメーターガイド](docs/parameters.md) を参照してください。

## 学習

ここでは **Irodori-TTS-v4.1-Small** の学習方法を説明します。他のバージョンのモデルを学習する場合は、対応するバージョンタグのドキュメントを参照してください。

### 1. 学習用マニフェストの準備

Hugging Faceデータセットの音声をDACVAEの潜在表現に符号化し、学習用のJSONLマニフェストを作成します。

```bash
uv run --no-sync python prepare_manifest.py \
  --dataset myorg/my_dataset \
  --split train \
  --audio-column audio \
  --text-column text \
  --caption-column caption \
  --speaker-column speaker \
  --output-manifest data/train_manifest.jsonl \
  --latent-dir data/latents \
  --device cuda
```

v4-Smallはテキスト、話者・参照音声、キャプションから学習します。3系統すべての条件付けを学習できるよう、利用可能であれば `speaker_id` と `caption` を含めてください。Speaker Inversionでは対象話者の音声から1つの共有話者埋め込みを学習するため、マニフェストに `speaker_id` は不要です。

マニフェストの `caption` は文字列のリストでも指定できます。その行を読み込むたびに、空でないキャプションがランダムに1つ選択されます。

次のような行を含むJSONLマニフェストが生成されます。

```json
{"text": "こんにちは", "caption": "落ち着いた、近い距離感の女性話者", "latent_path": "data/latents/00001.pt", "speaker_id": "myorg/my_dataset:speaker_001", "num_frames": 750}
```

### 2. モデル全体のファインチューニング

推論用チェックポイントから、単一GPUでv4-Smallをファインチューニングします。

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors
```

v4-Smallの設定では、RF本体、発話長予測器、共有テキスト・キャプションバックボーンをまとめて更新します。`--init-checkpoint` はモデルの重みを読み込み、オプティマイザーと学習率スケジュールを新しく開始します。
チェックポイントと付属の `tokenizer/` ディレクトリは一緒に保管してください。付属トークナイザーと埋め込み済みのテキストエンコーダー設定がある場合、学習に使用されます。
発話長予測器の詳細は [パラメーターガイド](docs/parameters.md#duration-predictor) を参照してください。

複数GPUによるDDP学習:

```bash
uv run --no-sync torchrun --nproc_per_node 4 train.py \
  --config configs/train_v4_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --device cuda
```

学習には `model` と `train` セクションを持つYAML設定ファイルを使用できます。CLI引数はYAMLの値より優先されます。すべてのオプションは `uv run --no-sync python train.py --help` で確認できます。モデルと学習設定の各項目の詳細は [パラメーターガイド](docs/parameters.md) を参照してください。

### 3. LoRAファインチューニング

公開済みの推論用重み（`.safetensors`）から学習を開始します。モデルの重みだけを初期化し、オプティマイザーとスケジューラーは新しく開始します。既定では、保存するアダプターに発話長予測器も含めます。

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_lora.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts_lora \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors
```

v4-SmallのLoRA設定は、既定で拡散モデルのAttentionを対象とし、発話長予測器をアダプターと一緒に保存します。共有ModernBERTバックボーンも調整する場合は、`pretrained_backbone_attn` または `pretrained_backbone_attn_mlp` のターゲットプリセットを選択してください。

LoRAのターゲットプリセット、アダプターの保存方法、学習の再開については [パラメーターガイド](docs/parameters.md) を参照してください。

### 4. Speaker Inversion

Speaker Inversionでは、ベースのIrodori-TTSモデルを固定し、少数の話者埋め込みトークンだけを学習します。推論のたびに参照音声を渡す代わりに、再利用できる話者の声質のチェックポイントを用意したい場合に利用できます。

対象話者の音声からマニフェストを作成し、v4-Smallから初期化します。

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_speaker_inversion.yaml \
  --manifest data/target_speaker_manifest.jsonl \
  --init-checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --output-dir outputs/speaker_inversion/name
```

保存されるのは埋め込み専用の `.speaker.safetensors` ファイルです。例として `outputs/speaker_inversion/name/checkpoint_final.speaker.safetensors` が生成されます。推論では、このファイルをベースモデルと組み合わせて使用します。

```bash
uv run --no-sync python infer.py \
  --checkpoint path/to/Irodori-TTS-v4.1-Small/model.safetensors \
  --ref-embed outputs/speaker_inversion/name/checkpoint_final.speaker.safetensors \
  --text "こんにちは、これは学習した話者埋め込みを使った推論です。" \
  --output-wav outputs/sample_speaker_inversion.wav
```

保存した埋め込みから学習を続ける場合は、設定内の `speaker_inversion_init_embedding` または `--speaker-inversion-init-embedding path/to/checkpoint.speaker.safetensors` を指定します。Speaker Inversionのチェックポイントには、学習状態全体を復元する `--resume` は使用しません。GPUメモリに余裕がない場合は、`gradient_checkpointing: true` または `--gradient-checkpointing` を指定してください。

### 5. 中断した学習の再開

学習用チェックポイントから学習を再開します。モデル全体の学習では `.pt`、LoRAではチェックポイントのディレクトリを使用します。どちらもオプティマイザー、スケジューラー、ステップ数を復元します。

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts \
  --resume outputs/irodori_tts/checkpoint_0010000.pt
```

LoRA学習の再開例:

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_lora.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_tts_lora \
  --resume outputs/irodori_tts_lora/checkpoint_0010000
```

LoRAチェックポイントを別の環境へ移し、保存されたベースモデルのパスが使えなくなった場合は、`--resume` と一緒に `--init-checkpoint path/to/base_model.safetensors` を指定してパスを上書きできます。

### 6. 学習用チェックポイントの変換

学習用チェックポイントを、推論専用のsafetensors形式に変換します。

```bash
uv run --no-sync python convert_checkpoint_to_safetensors.py outputs/checkpoint_final.pt
```

LoRAアダプターのチェックポイントも直接変換できます。

```bash
uv run --no-sync python convert_checkpoint_to_safetensors.py outputs/irodori_tts_lora/checkpoint_final
```

変換時にはLoRAアダプターをベースモデルへ自動的に結合するため、出力した `.safetensors` ファイルをそのまま推論に利用できます。結合しない場合は、アダプターのディレクトリを `infer.py --lora-adapter` またはGradioの対応する入力欄へ直接指定してください。

事前学習済みテキストエンコーダーを持つチェックポイントでは、safetensorsファイルと同じ場所に `tokenizer/` ディレクトリも出力し、ファイル内にエンコーダーの構造設定を埋め込みます。モデルを公開・移動する際は、safetensorsファイルと `tokenizer/` ディレクトリを一緒に扱ってください。

## Irodori-TTS-v4.1-Small-MF

[Aratako/Irodori-TTS-v4.1-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) は、[Aratako/Irodori-TTS-v4.1-Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) をMeanFlowで蒸留した、少ないステップで音声を生成するモデルです。MeanFlow推論の既定値は4ステップです。

蒸留中は条件エンコーダーと発話長予測器を固定し、追加した区間長埋め込みを含む生徒モデルのDiT全体を学習します。CLIとUIはMeanFlowチェックポイントを自動判定します。

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small-MF \
  --text "こんにちは、私はAIです。これは音声合成のテストです。" \
  --ref-wav path/to/reference.wav \
  --output-wav outputs/sample_meanflow.wav
```

蒸留には `configs/train_v4_small_meanflow.yaml` を使用します。

```bash
uv run --no-sync python train.py \
  --config configs/train_v4_small_meanflow.yaml \
  --manifest data/train_manifest.jsonl \
  --output-dir outputs/irodori_v4_1_meanflow
```

開始前に、設定内の `train.teacher_checkpoint` を指定してください。推論と蒸留の詳細は [MeanFlowガイド](docs/meanflow.md) を参照してください。

## 量子化

量子化したIrodori-TTSは、推論時にTTSモデルが使用するメモリを削減できます。量子化済みのv4-Smallチェックポイントは [Aratako/Irodori-TTS-v4.1-Small-Quantized](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-Quantized) から入手できます。Hugging FaceリポジトリIDの末尾にサブディレクトリ名を付け、使用する種類を選択します。

```bash
uv run --no-sync python infer.py \
  --hf-checkpoint Aratako/Irodori-TTS-v4.1-Small-Quantized/int8-weight-only \
  --model-device cpu \
  --codec-device cpu \
  --model-precision fp32 \
  --text "こんにちは、私はAIです。" \
  --no-ref \
  --output-wav outputs/sample_int8.wav
```

対応する方式は `int8-weight-only`（W8A16）、`int8-dynamic`（W8A8）、`int4-weight-only`（W4A16、既定のグループサイズは128）、`float8-weight-only`（FP8重みとBF16活性値）、`float8-dynamic`（FP8重みと活性値）です。INT4 weight-onlyはCUDA tinygemmカーネルを使用し、Compute Capability 8.0以降が必要です。選択したモデルと、そのモデルのトークナイザーだけをダウンロードします。

`--model-precision` は、量子化されていない層と浮動小数点の活性値を制御します。量子化済みの重みは保存時の量子化形式を維持します。CPU/MPSでは `fp32` を使用してください。INT4とFP8の実行には対応するハードウェアが必要です。上の例では、CPUでINT8を使用しています。

他の互換性のある推論用チェックポイントをローカルで量子化するには、`quantize_checkpoint.py` を使用します。既定の方式はINT8 weight-onlyです。

```bash
uv run --no-sync python quantize_checkpoint.py path/to/model.safetensors \
  --quantization int8-weight-only \
  --output path/to/quantized/model.safetensors
```

既定の `core` プロファイルでは、テキスト・話者・拡散TransformerブロックのAttentionとMLPの重みを量子化します。プロジェクター、AdaLN、発話長予測器、コーデックは量子化しません。より広い範囲を量子化して試す場合は `--profile all-linear` を使用できます。

量子化済みベースモデルでも、`--lora-adapter` による動的なアダプター読み込みに対応しています。アダプターは、対応する非量子化のベースモデルで学習してください。

## プロジェクト構成

```text
Irodori-TTS-nonWatermark/
├── train.py                    # Training entry point (DDP support)
├── infer.py                    # CLI inference
├── gradio_app.py               # Gradio web UI
├── gradio_app_voicedesign.py   # Gradio web UI for VoiceDesign checkpoints
├── prepare_manifest.py         # Dataset -> DACVAE latent preprocessing
├── convert_checkpoint_to_safetensors.py  # Checkpoint converter
├── quantize_checkpoint.py      # torchao checkpoint quantization
│
├── docs/
│   ├── meanflow.md           # MeanFlow inference and distillation guide
│   └── parameters.md         # Detailed parameter guide
│
├── irodori_tts/                # Core library
│   ├── attention.py            # Mask-aware SDPA and optional FlashAttention-3 dispatch
│   ├── model.py                # TextToLatentRFDiT architecture
│   ├── meanflow.py             # MeanFlow target construction and sampling
│   ├── rf.py                   # Rectified Flow utilities & Euler CFG sampling
│   ├── codec.py                # DACVAE codec wrapper
│   ├── dataset.py              # Dataset and collator
│   ├── tokenizer.py            # Pretrained LLM tokenizer wrapper
│   ├── config.py               # Model and training config dataclasses
│   ├── inference_runtime.py    # Cached, thread-safe inference runtime
│   ├── lora.py                 # PEFT LoRA integration helpers
│   ├── quantization.py         # torchao checkpoint serialization/load helpers
│   ├── speaker_inversion.py    # Speaker Inversion embedding save/load helpers
│   ├── text_normalization.py   # Japanese text normalization
│   ├── optim.py                # Muon + AdamW optimizer
│   └── progress.py             # Training progress tracker
│
└── configs/
    ├── train_v4_small.yaml                    # Irodori-TTS-v4-Small training config
    ├── train_v4_small_duration.yaml           # v4.1-Small duration-only update
    ├── train_v4_small_meanflow.yaml           # v4.1-Small MeanFlow distillation
    ├── train_v4_small_lora.yaml               # v4-Small LoRA fine-tuning config
    ├── train_v4_small_speaker_inversion.yaml  # v4-Small Speaker Inversion config
    ├── train_v4_large.yaml                    # v4-Large body training
    ├── train_v4_large_duration.yaml           # v4-Large duration predictor training
    ├── train_500m_v3_phase1_body.yaml        # 500M v3 body training config
    ├── train_500m_v3_phase2_duration.yaml    # 500M v3 duration-predictor training config
    ├── train_500m_v3_voice_design_phase1_body.yaml     # 600M v3 VoiceDesign body config
    ├── train_500m_v3_voice_design_phase2_duration.yaml # 600M v3 VoiceDesign duration config
    ├── train_500m_v3_voice_design_lora.yaml            # 600M v3 VoiceDesign RF+duration LoRA config
    ├── train_500m_v3_lora.yaml               # 500M v3 LoRA fine-tuning config
    ├── train_500m_v3_speaker_inversion.yaml  # 500M v3 Speaker Inversion config
    ├── train_500m_v2.yaml                    # 500M v2 backward-compatible model config
    ├── train_500m_v2_lora.yaml               # 500M v2 LoRA fine-tuning config
    ├── train_500m_v2_voice_design.yaml       # 500M v2 VoiceDesign full fine-tuning config
    ├── train_500m_v2_voice_design_lora.yaml  # 500M v2 VoiceDesign LoRA fine-tuning config
    ├── train_500m.yaml                       # 500M v1 model config
    └── train_2.5b.yaml                       # 2.5B parameter model config
```

## ライセンス

- **コード**: [MIT License](LICENSE)
- **モデルの重み**: ライセンスの詳細は [Irodori-TTS-v4.1-Smallのモデルカード](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) を参照してください

## 謝辞

このプロジェクトは、次の研究・ソフトウェアに基づいています。

- [Echo-TTS](https://jordandarefsky.com/blog/2025/echo/) — モデル構造と学習設計の参考
- [dots.tts](https://github.com/studio-dots-ai/dots.tts) — MeanFlow実装の参考
- [DACVAE](https://github.com/facebookresearch/dacvae) — 音声VAE

## 引用

```bibtex
@misc{irodori-tts,
  author = {Chihiro Arata},
  title = {Irodori-TTS: A Flow Matching-based Text-to-Speech Model with Emoji-driven Style Control},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/Aratako/Irodori-TTS}}
}
```

## スポンサー

Irodori-TTSの開発を支援してくださるスポンサーの皆様に感謝します。

- [オナカユル](https://github.com/onaka-yurusugi)
- [黒神](https://github.com/kokushin)
