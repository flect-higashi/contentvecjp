# Downstream Task

This directory contains scripts for evaluating pre-trained ContentVec and other
encoder models on downstream automatic speech recognition (ASR) tasks using
Character Error Rate (CER) and Word Error Rate (WER) metrics.

## Overview

The downstream task trains an additional head (LSTM) to minimize CTC (Connectionist Temporal Classification) loss while keeping the encoder frozen to evaluate the quality of learned
representations for speech recognition. This provides a quantitative measure of
how well the encoder captures phonetic and linguistic information.

## Evaluation Metrics

### Character Error Rate (CER)

CER measures the edit distance between predicted and reference transcriptions
at the character level. It is calculated as:

```txt
CER = (S + D + I) / N
```

Where:

- S = Number of substitutions
- D = Number of deletions
- I = Number of insertions
- N = Total number of characters in reference

Lower CER indicates better performance. CER is particularly useful for
character-based languages like Japanese.

### Word Error Rate (WER)

WER measures the edit distance at the word level using the same formula as CER,
but counting word-level errors instead of character-level errors. It provides
insight into semantic accuracy.

## Usage

### Install dependencies

Install libraries written in requirements.txt

### Download JSUT corpus

Download JSUT corpus from [project page](https://sites.google.com/site/shinnosuketakamichi/publication/jsut).

### Create TSV files

Create train, valid, and test tsv files by splitting into 90, 5, and 5 percents of dataset, respectively:

```
python create_tsv.py --jsut_root <path/to/jsut> --outdir ./
```

### Training Mode

Train a CTC decoder on top of a pre-trained encoder:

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

### Evaluation Mode

Evaluate a trained model on the test set:

```
python train_decoder.py \
    --model contentvec \
    --contentvec_ckpt /path/to/contentvec.pt \
    --mode eval \
    --test_manifest /path/to/test.tsv \
    --output ./results \
    --batch_size 8 \
    --sample_rate 16000 \
    --use_beam_search (Optional)\
    --beam_width 10 (Optional)
```

## Command-Line Arguments

### Required Arguments

- `--model`: Encoder model type (`contentvecjp` or `hubert-jp`)
- `--train_manifest`: Path to training data manifest (TSV format) (default: `""`)
- `--valid_manifest`: Path to validation data manifest (TSV format) (default: `""`)
- `--test_manifest`: Path to test data manifest (TSV format) (default: `""`)

#### Model Configuration

- `--contentvec_ckpt`: Path to ContentVec checkpoint (default: `""` required when model is ContentVecJP)
- `--output`: Output directory for results (default: `./result`)

#### Training Configuration

- `--mode`: Operation mode - `train` or `eval` (default: `train`)
- `--batch_size`: Micro-batch size (default: `32`)
- `--accumulation_steps`: Number of gradient accumulation steps (default: `1`)
- `--epochs`: Number of training epochs (default: `1000`)
- `--lr`: Learning rate (default: `1e-4`)
- `--max_grad_norm`: Maximum gradient norm for clipping (default: `5.0`)

#### Decoding Configuration

- `--use_beam_search`: Use beam search instead of greedy decoding
- `--beam_width`: Beam width for beam search (default: `10`)

#### Hardware Configuration

- `--device`: Device to use - `cuda` or `cpu` (default: `cuda`)
- `--sample_rate`: Audio sample rate in Hz (default: `16000`)

## Effective Batch Size

The effective batch size is calculated as:

```txt
Effective Batch Size = batch_size × accumulation_steps
```

For example, with `--batch_size 16` and `--accumulation_steps 2`, the effective
batch size is 32. This allows training with larger batch sizes on limited GPU
memory.

## Output

The training script saves:

- `best_{model}_ctc.pt`: Best model checkpoint based on validation CER
- Training logs showing loss, CER, and WER for each epoch

## Decoding Strategies

### Greedy Decoding (Default)

Selects the most probable character at each time step. This is fast but may not produce
optimal results.

### Beam Search Decoding

Explores multiple hypotheses simultaneously, typically producing better results
at the cost of increased computation time. Enable with `--use_beam_search`.

## Example Output Format

During training, you will see output like:

```txt
===== Epoch 10/50 (lr=0.000100) =====
Training: 100%|██████████| 150/150 [05:23<00:00]
[Epoch 10] train_loss=2.3456
Evaluating: 100%|██████████| 30/30 [00:45<00:00]
[Epoch 10] valid_loss=2.1234, CER=15.43%, WER=32.18%
[Epoch 10] New best CER, saved to ./results/best_contentvec_ctc.pt
```
