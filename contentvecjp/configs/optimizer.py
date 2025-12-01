"""
Dataclass for optimizer configuration.
Adopted from ContentVec https://github.com/auspicious3000/contentvec,
licenced under the MIT licence found in the
https://github.com/auspicious3000/contentvec/blob/main/LICENSE.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
from dataclasses import dataclass, field


@dataclass
class ContentvecOptimizerConfig:
    lr: list = field(
        default_factory=lambda: [0.001],
        metadata={"help": "Learning rate for the optimizer."},
    )
    adam_betas: tuple = field(
        default_factory=lambda: (0.9, 0.98),
        metadata={"help": "Betas for the Adam optimizer."},
    )
    adam_eps: float = field(
        default=1e-08,
        metadata={"help": "Epsilon for the Adam optimizer."},
    )
    weight_decay: float = field(
        default=0.01,
        metadata={"help": "Weight decay for the optimizer."},
    )
    warmup_updates: int = field(
        default=4000,
        metadata={"help": "Number of warmup updates."},
    )
    max_update: int = field(
        default=100000,
        metadata={"help": "Maximum number of updates."},
    )
    clip_norm: float = field(
        default=10.0,
        metadata={"help": "Value of gradient clipping."},
    )
    update_freq: int = field(
        default=36,
        metadata={"help": "Number of updates to accumulate gradients over."},
    )
