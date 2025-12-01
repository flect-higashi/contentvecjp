# Upstream Task: Teacher Label Generation

This directory contains scripts and tools for generating teacher labels
and speaker embeddings used in model training. The pipeline processes Japanese speech
datasets (JVS and ReazonSpeech) to create labels.

> [!IMPORTANT]
> Currently, we use JVS corpus, but may be changed.

## Prerequisites

### Required Datasets

1. **JVS Corpus**: Download from the official source and place in
   `<project_root>/jvs_ver1`
2. **ReazonSpeech**: Downloaded automatically during pipeline execution

## Usage

```bash
bash generate_labels.sh
```

During the process, you can monitor progress through log files.
After the process is completed, the created labels and speaker embedding dictionary is placed in `<project_root>/contentvecjp/input/input_{NUM_CLUSTER}`.

> [!IMPORTANT]
> The complete pipeline several days on a single node and create data larger than 1.5 TB.

## Key Parameters

- **FEAT_TYPE**: `hubert-jp` (Japanese HuBERT model)
- **LAYER_INDEX**: `7` (7th layer features)
- **NUM_CLUSTER**: `100` (k-means clusters)
- **NUM_RANK**: `40` (number of chunks of dataset)
- **NUM_GPU**: `1` (number of GPUs)

## Logs

All logs are saved in `logs/`:

- `logs/jvs/log_run.log`: JVS processing logs
- `logs/reazonspeech/log_run.log`: ReazonSpeech processing logs
- `logs/log_run_final.log`: Final processing logs
- `logs/log_complete.log`: Completion status of each step
