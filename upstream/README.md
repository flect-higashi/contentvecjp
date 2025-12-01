# 上流タスク: 教師ラベル生成

このディレクトリには、モデル訓練で使用する教師ラベルおよび話者埋め込みを生成するためのスクリプトとツールが含まれています。このパイプラインは日本語音声データセット（JVSおよびReazonSpeech）を処理してラベルを作成します。

English version is [here](./README_EN.md)

> [!IMPORTANT]
> 現在はJVSコーパスを使用していますが、これは後に変更される可能性があります。

## 前提条件

### 必要なデータセット

1. **JVSコーパス**: 公式ソースからダウンロードし、
   `<proj_root>/jvs_ver1` に展開してください。
2. **ReazonSpeech**: パイプライン実行中に自動でダウンロードされます。

## 使用方法

```bash
bash generate_labels.sh
```

処理中はログファイルで進捗を確認できます。
処理完了後、生成されたラベルと話者埋め込み辞書は `<project_root>/contentvecjp/input/input_{NUM_CLUSTER}` に配置されます。

> [!IMPORTANT]
> パイプラインの完了には単一ノードで数日を要し、生成データは最低でも1.5TBになります。

## 主要パラメータ

- **FEAT_TYPE**: `hubert-jp` (日本語HuBERTモデル)
- **LAYER_INDEX**: `7` (第7層の特徴量)
- **NUM_CLUSTER**: `100` (k-meansクラスタ数)
- **NUM_RANK**: `40` (データセットのチャンク数)
- **NUM_GPU**: `1` (GPU数)

## ログ

すべてのログは `logs/` に保存されます:

- `logs/jvs/log_run.log`: JVS処理ログ
- `logs/reazonspeech/log_run.log`: ReazonSpeech処理ログ
- `logs/log_run_final.log`: 最終処理ログ
- `logs/log_complete.log`: 各ステップの完了ステータス

