"""
Dataclass for data related pretraining configuration.
Adopted from ContentVec https://github.com/auspicious3000/contentvec,
licenced under the MIT licence found in the
https://github.com/auspicious3000/contentvec/blob/main/LICENSE.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ContentvecPretrainingConfig:
    data: str = field(metadata={"help": "Path to data directory"})
    fine_tuning: bool = field(default=False, metadata={
                              "help": "Whether to fine-tune the model"})
    labels: List[str] = field(default_factory=lambda: ["ltr"], metadata={
                              "help": "List of label types"})
    label_dir: Optional[str] = field(
        default=None, metadata={"help": "Path to label directory"})
    label_rate: int = field(
        default=-1, metadata={"help": "Label sampling rate"})
    sample_rate: int = field(default=16_000, metadata={
                             "help": "Audio sampling rate"})
    max_tokens: int = field(
        default=10000, metadata={"help": "Maximum number of tokens per batch"})
    normalize: bool = field(default=False, metadata={
                            "help": "Whether to normalize audio"})
    enable_padding: bool = field(default=False, metadata={
                                 "help": "Enable padding for audio samples"})
    max_keep_size: Optional[int] = field(
        default=None, metadata={"help": "Maximum size of samples to keep"})
    max_sample_size: Optional[int] = field(
        default=None, metadata={"help": "Maximum size of samples"})
    min_sample_size: Optional[int] = field(
        default=None, metadata={"help": "Minimum size of samples"})
    single_target: Optional[bool] = field(
        default=False, metadata={"help": "Whether to use a single target"})
    random_crop: Optional[bool] = field(
        default=True, metadata={"help": "Enable random cropping of audio"})
    crop: Optional[bool] = field(default=False, metadata={
                                 "help": "Enable cropping of audio"})
    pad_audio: Optional[bool] = field(
        default=False, metadata={"help": "Enable audio padding"})
    spk2info: Optional[str] = field(
        default=None, metadata={"help": "Path to speaker information file"})
    batch_size: int = field(
        default=32, metadata={"help": "Batch size"})
    num_workers: int = field(
        default=4, metadata={"help": "Number of workers"})
