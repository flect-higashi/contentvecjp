"""
Dataclass for Contentvec model configuration.
Adopted from ContentVec https://github.com/auspicious3000/contentvec,
licenced under the MIT licence found in the
https://github.com/auspicious3000/contentvec/blob/main/LICENSE.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
from dataclasses import dataclass, field
from contentvecjp.utils import ChoiceEnum
from typing import List, Tuple


@dataclass
class ContentvecConfig:
    label_rate: int = field(
        default=50, metadata={"help": "label rate for the model"}
    )
    extractor_mode: ChoiceEnum = field(
        default="default",
        metadata={
            "choices": ["default", "group_norm_masked", "layer_norm"],
            "help": "mode for feature extraction"
        }
    )
    encoder_layers: int = field(
        default=12, metadata={"help": "number of encoder layers"}
    )
    encoder_layers_1: int = field(
        default=3, metadata={"help": "number of encoder layers for the first block"}
    )
    encoder_embed_dim: int = field(
        default=768, metadata={"help": "dimension of encoder embeddings"}
    )
    encoder_ffn_embed_dim: int | List[int] = field(
        default=3072, metadata={"help": "dimension of encoder feedforward network"}
    )
    encoder_attention_heads: int | List[int] = field(
        default=12, metadata={"help": "number of attention heads in encoder"}
    )
    activation_fn: ChoiceEnum = field(
        default="gelu", metadata={"help": "activation function"}
    )
    ctr_layers: List[int] = field(
        default_factory=lambda: [], metadata={"help": "list of contrastive layers"}
    )
    dropout: float = field(
        default=0.1, metadata={"help": "dropout probability"}
    )
    attention_dropout: float = field(
        default=0.1, metadata={"help": "dropout probability for attention layers"}
    )
    activation_dropout: float = field(
        default=0.0, metadata={"help": "dropout probability for activation layers"}
    )
    encoder_layerdrop: float = field(
        default=0.0, metadata={"help": "dropout probability for encoder layers"}
    )
    dropout_input: float = field(
        default=0.0, metadata={"help": "dropout probability for input layers"}
    )
    dropout_features: float = field(
        default=0.0, metadata={"help": "dropout probability for feature layers"}
    )
    final_dim: int = field(
        default=0, metadata={"help": "final dimension"}
    )
    untie_final_proj: bool = field(
        default=False, metadata={"help": "whether to untie final projection"}
    )
    layer_norm_first: bool = field(
        default=False, metadata={"help": "whether to apply layer norm first"}
    )
    conv_feature_layers: str = field(
        default="[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2",
        metadata={"help": "convolutional feature layers"}
    )
    conv_bias: bool = field(
        default=False, metadata={"help": "whether to use bias in convolutional layers"}
    )
    logit_temp: float = field(
        default=0.1, metadata={"help": "logit temperature"}
    )
    logit_temp_ctr: float = field(
        default=0.1, metadata={"help": "logit temperature for contrastive loss"}
    )
    target_glu: bool = field(
        default=False, metadata={"help": "whether to use GLU for target projection"}
    )
    feature_grad_mult: float = field(
        default=1.0, metadata={"help": "gradient multiplier for features"}
    )
    mask_length: int = field(
        default=10, metadata={"help": "length of mask"}
    )
    mask_prob: float = field(
        default=0.65, metadata={"help": "probability of masking"}
    )
    mask_selection: ChoiceEnum = field(
        default="static", metadata={"help": "mask selection strategy"}
    )
    mask_other: float = field(
        default=0, metadata={"help": "probability of masking other tokens"}
    )
    no_mask_overlap: bool = field(
        default=False, metadata={"help": "whether to allow overlap in masking"}
    )
    mask_min_space: int = field(
        default=1, metadata={"help": "minimum space between masks"}
    )
    mask_channel_length: int = field(
        default=10, metadata={"help": "length of channel mask"}
    )
    mask_channel_prob: float = field(
        default=0.0, metadata={"help": "probability of masking channels"}
    )
    mask_channel_selection: ChoiceEnum = field(
        default="static", metadata={"help": "channel mask selection strategy"}
    )
    mask_channel_other: float = field(
        default=0, metadata={"help": "probability of masking other channel tokens"}
    )
    no_mask_channel_overlap: bool = field(
        default=False, metadata={"help": "whether to allow overlap in channel masking"}
    )
    mask_channel_min_space: int = field(
        default=1, metadata={"help": "minimum space between channel masks"}
    )
    num_negatives: int = field(
        default=100, metadata={"help": "number of negative samples"}
    )
    cross_sample_negatives: int = field(
        default=0, metadata={"help": "number of cross sample negative samples"}
    )
    conv_pos: int = field(
        default=128, metadata={"help": "convolutional positional embedding dimension"}
    )
    conv_pos_groups: int = field(
        default=16, metadata={"help": "number of groups for convolutional positional embeddings"}
    )
    latent_temp: Tuple[float, float, float] = field(
        default=(2, 0.5, 0.999995), metadata={"help": "latent temperature parameters"}
    )
    skip_masked: bool = field(
        default=False, metadata={"help": "whether to skip masked tokens"}
    )
    skip_nomask: bool = field(
        default=False, metadata={"help": "whether to skip non-masked tokens"}
    )
    remove_unused_parameters: bool = field(
        default=False, metadata={"help": "whether to remove pretraining modules"}
    )
