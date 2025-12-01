# ダウンストリームタスク

このディレクトリには、事前学習済みContentVecおよびその他のエンコーダモデルを、
文字誤り率（CER）および単語誤り率（WER）指標を用いて、
ダウンストリームの自動音声認識（ASR）タスクで評価するためのスクリプトが含まれています。

English version is [here](./README_EN.md)

## 概要

ダウンストリームタスクでは、エンコーダを固定した状態で追加のヘッド（LSTM）をCTC（Connectionist Temporal Classification）損失を最小化するように学習させ、その後入力音声を書き起こすことで音声認識向けに学習された表現の品質を評価します。これにより、エンコーダが情報をどの程度正確に捕捉しているかを定量的に測定できます。

## 評価指標

### 文字誤り率（CER）

CERは予測転写と参照転写間の文字レベル編集距離を測定します。

```txt
CER = (S + D + I) / N
```

ここで：

- S = 置換数
- D = 削除数
- I = 挿入数
- N = 参照文字列の総文字数

CERが低いほど性能が良いことを示します。

### 単語誤り率 (WER)

WERはCERと同じ式を用い、単語レベルの誤りをカウントすることで単語レベルの編集距離を測定します。

## 使用方法

## 必要なライブラリのインストール

requirements.txtにあるライブラリをインストールしてください。

### JSUTコーパスのダウンロード

JSUTコーパスを[プロジェクトページ](https://sites.google.com/site/shinnosuketakamichi/publication/jsut)からダウンロードしてください。

### TSVファイルの作成

データセットを90%、5%、5%に分割し、それぞれtrain、valid、test用のtsvファイルを作成します：

```
python create_tsv.py --jsut_root <path/to/jsut> --outdir ./
```

### トレーニングモード

事前学習済みエンコーダを凍結させて、CTCデコーダを学習させます：

```
python train_decoder.py \
    --model contentvec \
    --contentvec_ckpt /path/to/contentvec.pt \
    --mode train \
    --train_manifest /path/to/train.tsv \
    --valid_manifest /path/to/valid.tsv \
    --output ./results \
    --batch_size 8 \
    --accumulation_steps 4 \
    --epochs 100 \
    --lr 1e-4 \
    --sample_rate 16000
```

### 評価モード

トレーニング済みモデルをテストセットで評価します:

```
python train_decoder.py \
    --model contentvec \
    --contentvec_ckpt /path/to/contentvec.pt \
    --mode eval \
    --test_manifest /path/to/test.tsv \
    --output ./results \
    --batch_size 8 \
    --sample_rate 16000 \
    --use_beam_search (オプション)\
    --beam_width 10 (オプション)
```

## コマンドライン引数

### 必須引数

- `--model`: エンコーダモデルタイプ (`contentvecjp` または `hubert-jp`)
- `--train_manifest`: トレーニングデータマニフェストのパス (TSV形式) (デフォルト: `""`)
- `--valid_manifest`: 検証データマニフェストのパス (TSV形式) (デフォルト: `""`)
- `--test_manifest`: テストデータマニフェストのパス（TSV形式）（デフォルト: `""`）

#### モデル設定

- `--contentvec_ckpt`: ContentVecチェックポイントのパス（デフォルト: `""`。モデルがContentVecJPの場合に必須）
- `--output`: 結果出力ディレクトリ（デフォルト: `./result`）

#### トレーニング設定

- `--mode`: 動作モード - `train` または `eval` (デフォルト: `train`)
- `--batch_size`: マイクロバッチサイズ (デフォルト: `32`)
- `--accumulation_steps`: 勾配蓄積ステップ数 (デフォルト: `1`)
- `--epochs`: トレーニングエポック数 (デフォルト: `1000`)
- `--lr`: 学習率 (デフォルト: `1e-4`)
- `--max_grad_norm`: クリッピング用最大勾配ノルム (デフォルト: `5.0`)

#### 復号設定

- `--use_beam_search`: 貪欲復号の代わりにビームサーチを使用
- `--beam_width`: ビームサーチのビーム幅（デフォルト: `10`）

#### ハードウェア設定

- `--device`: 使用デバイス - `cuda` または `cpu`（デフォルト: `cuda`）
- `--sample_rate`: オーディオサンプリングレート（Hz）（デフォルト: `16000`）

## 有効バッチサイズ

有効バッチサイズは以下のように計算されます：

```txt
有効バッチサイズ = バッチサイズ × 累積ステップ数
```

例：`--batch_size 16` および `--accumulation_steps 2` の場合、有効バッチサイズは 32 となります。これにより、限られた GPU メモリ上でより大きなバッチサイズでのトレーニングが可能になります。

## 出力

トレーニングスクリプトは以下のファイルを保存します：

- `best_{model}_ctc.pt`: 検証CERに基づく最良モデルチェックポイント
- 各エポックごとの損失、CER、WERを示すトレーニングログ

## デコード方法

### Greedy Decoding(貪欲法によるデコードディング) (デフォルト)

各時間ステップで最も確率の高い文字を選択します。高速ですが最適な結果が得られない場合があるので、学習時に使用します。

### ビームサーチによるデコーディング

複数の仮説を同時に探索し、通常はGreedy Decodingより良い結果を生成します。`--use_beam_search` で有効化します。ビームサーチが大きいほど正確になる傾向にありますが、その分計算コストが増加します。
推論時での使用を推奨します。

## 学習中の出力

トレーニング中は、以下のような出力が表示されます：

```txt
===== Epoch 10/50 (lr=0.000100) =====
Training: 100%|██████████| 150/150 [05:23<00:00]
[Epoch 10] train_loss=2.3456
Evaluating: 100%|██████████| 30/30 [00:45<00:00]
[Epoch 10] valid_loss=2.1234, CER=15.43%, WER=32.18%
[Epoch 10] New best CER, saved to ./results/best_contentvec_ctc.pt
```
