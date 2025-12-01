# ContentVecJP

This repository provides code to train [ContentVec](https://arxiv.org/abs/2204.09224) with Japanese speech datasets.

## Overview

ContentVecJP adapts the original ContentVec framework for Japanese speech processing. The project includes:

- Pre-processing utilities for Japanese speech datasets (currently uses JVS corpus and ReazonSpeech)
- Creation scripts of teacher labels
- Training scripts for ContentVecJP models
- Model Evaluation scripts (evaluate CER/WER using a CTC decoder with JVS corpus)

> [!IMPORTANT]
> This repository, especially upstream task, is under construction to improve model accuracy. Therefore, breaking changes may be introduced.

## Requirements

Our code is based on PyTorch, TorchAudio, and PyTorch Lightning version 2.5 or higher.

Please install the required packages with Python 3.11 or higher.

```bash
# Clone the repository (including submodule, speech-resynthesis)
git clone https://github.com/flect-higashi/ContentVecJP.git --recursive
cd ContentVecJP

# Install dependencies with Poetry
poetry install

# or Install dependencies with pip
pip install -e .
```

## Usage

### 1. Run upstream tasks to create teacher label

See the [README](./upstream/README.md) in the upstream directory for details.

### 2. Training ContentVecJP

Currently, it has been tested with a single GPU using a gradient accumulation technique while the original version was designed for training with 36 GPUs.

Model training process is recommended with 32 GB or higher VRAM under a default configuration.

To perform training with the default configuration, run `bash run_single.sh` after completing the upstream task.

Otherwise, you can also run with custom configurations, such as multi-node/multi-GPU setups, using
Python's training script as follows after updating configurations and training script.

```bash
python train_contentvec.py -i <your_yaml_config>
```

### 3. Run downstream task for evaluation

See [README](./downstream/README.md) in downstream directory for details.

## Pre-trained Models and Inference

TBA

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
However, some files are licensed under different terms. See each file for details.

## Dataset

- JVS corpus: Used for creating teacher labels (will be unused). It is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.en), but audio data is restricted to a non-commercial use. See [paper](https://arxiv.org/abs/1908.06248) and [project page](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus).

- ReazonSpeech: Used for creating teacher labels and model training. It is licensed under [CDLA 1.0](https://cdla.dev/sharing-1-0/), but you must agree that you will use the dataset solely for purposes covered under Japanese Copyright Act Article 30-4. See [paper](https://huggingface.co/datasets/reazon-research/reazonspeech) and [project page](https://huggingface.co/datasets/reazon-research/reazonspeech).

- JVS corpus: Used for evaluate pre-trained model. It is licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/deed.en), but audio data is restricted to a non-commercial use. See [paper](https://arxiv.org/abs/1711.00354) and [project page](https://sites.google.com/site/shinnosuketakamichi/research-topics/jsut).

## Acknowledgments

We thank the authors of the following projects for open-sourcing their code:

- [ContentVec](https://github.com/auspicious3000/contentvec) - Original implementation
- [HuBERT(TorchAudio)](https://github.com/pytorch/audio/tree/main/examples/hubert) - Pre-training process
- [Xvector-JtubeSpeech](https://github.com/sarulab-speech/xvector_jtubespeech) - Speaker embedding extraction
- [Kushinada-HuBERT-Base](https://huggingface.co/imprt/kushinada-hubert-base) - Extract features from audio
- Libraries listed in the [dependency](./pyproject.toml) file.
