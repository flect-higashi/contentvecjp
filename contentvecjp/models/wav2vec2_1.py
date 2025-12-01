"""
Wav2Vec2 model definition.
Adopted from ContentVec https://github.com/auspicious3000/contentvec,
licenced under the MIT licence found in the
https://github.com/auspicious3000/contentvec/blob/main/LICENSE.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple

from contentvecjp.modules import (
    Fp32LayerNorm,
    Fp32GroupNorm,
    GroupNormMasked,
    CondLayerNorm,
    TransposeLast,
    SamePad,
    MultiheadAttention,
)
from contentvecjp.utils import (
    get_activation_fn,
    index_put,
    lengths_to_padding_mask,
)


def init_bert_params(module):
    """
    Initialize the weights specific to the BERT Model.
    This overrides the default initializations depending on the specified arguments.
        1. If normal_init_linear_weights is set then weights of linear
           layer will be initialized using the normal distribution and
           bais will be set to the specified value.
        2. If normal_init_embed_weights is set then weights of embedding
           layer will be initialized using the normal distribution.
        3. If normal_init_proj_weights is set then weights of
           in_project_weight for MultiHeadAttention initialized using
           the normal distribution (to be validated).
    """

    def normal_(data):
        # with FSDP, module params will be on CUDA, so we cast them back to CPU
        # so that the RNG is consistent with and without FSDP
        data.copy_(data.cpu().normal_(mean=0.0, std=0.02).to(data.device))

    if isinstance(module, nn.Linear):
        normal_(module.weight.data)
        if module.bias is not None:
            module.bias.data.zero_()
    if isinstance(module, nn.Embedding):
        normal_(module.weight.data)
        if module.padding_idx is not None:
            module.weight.data[module.padding_idx].zero_()
    if isinstance(module, MultiheadAttention):
        normal_(module.q_proj.weight.data)
        normal_(module.k_proj.weight.data)
        normal_(module.v_proj.weight.data)


class TransformerSentenceEncoderLayer(nn.Module):
    """
    Implements a Transformer Encoder Layer used in BERT/XLM style pre-trained
    models.
    """

    def __init__(
        self,
        embedding_dim: float = 768,
        ffn_embedding_dim: float = 3072,
        num_attention_heads: int = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        activation_fn: str = "relu",
        layer_norm_first: bool = False,
    ) -> None:

        super().__init__()
        # Initialize parameters
        self.embedding_dim = embedding_dim
        self.dropout = dropout
        self.activation_dropout = activation_dropout

        # Initialize blocks
        self.activation_fn = get_activation_fn(activation_fn)
        self.self_attn = MultiheadAttention(
            self.embedding_dim,
            num_attention_heads,
            dropout=attention_dropout,
            self_attention=True,
        )
        self.self_attn_layer_norm = nn.LayerNorm(self.embedding_dim)

        self.dropout1 = nn.Dropout(dropout)
        self.layer_norm_first = layer_norm_first
        # layer norm associated with the position wise feed-forward NN
        self.final_layer_norm = nn.LayerNorm(self.embedding_dim)

        self.dropout2 = nn.Dropout(self.activation_dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.fc1 = nn.Linear(self.embedding_dim, ffn_embedding_dim)
        self.fc2 = nn.Linear(ffn_embedding_dim, self.embedding_dim)

    def forward(
        self,
        x: torch.Tensor,
        self_attn_mask: torch.Tensor = None,
        self_attn_padding_mask: torch.Tensor = None,
        need_weights: bool = False,
        att_args=None,
    ):
        """
        LayerNorm is applied either before or after the self-attention/ffn
        modules similar to the original Transformer imlementation.
        """
        residual = x

        if self.layer_norm_first:
            x = self.self_attn_layer_norm(x)
            x, attn = self.self_attn(
                query=x,
                key=x,
                value=x,
                key_padding_mask=self_attn_padding_mask,
                attn_mask=self_attn_mask,
                need_weights=False,
            )
            x = self.dropout1(x)
            x = residual + x
            residual = x

            x = self.final_layer_norm(x)
            x = self.activation_fn(self.fc1(x))
            x = self.dropout2(x)
            x = self.fc2(x)

            layer_result = x

            x = self.dropout3(x)
            x = residual + x
        else:
            x, attn = self.self_attn(
                query=x,
                key=x,
                value=x,
                key_padding_mask=self_attn_padding_mask,
                need_weights=False,
            )
            x = self.dropout1(x)
            x = residual + x
            x = self.self_attn_layer_norm(x)
            residual = x

            x = self.activation_fn(self.fc1(x))
            x = self.dropout2(x)
            x = self.fc2(x)

            layer_result = x

            x = self.dropout3(x)
            x = residual + x
            x = self.final_layer_norm(x)

        return x, (attn, layer_result)


class ConvFeatureExtractionModel(nn.Module):
    """
    Convolutional Feature Extraction Model.
    This model applies a series of convolutional layers to extract features
    from input sequences. It supports various normalization techniques
    (layer normalization, group normalization) and dropout.
    """

    def __init__(
        self,
        conv_layers: List[Tuple[int, int, int]],
        dropout: float = 0.0,
        mode: str = "default",
        conv_bias: bool = False,
    ) -> None:
        """
        Initialize the ConvFeatureExtractionModel.
        Parameters
        ----------
        conv_layers : List[Tuple[int, int, int]]
            List of tuples defining the convolutional layers.
            Each tuple contains (output_dim, kernel_size, stride).
        dropout : float, optional
            Dropout probability, by default 0.0.
        mode : str, optional
            Mode for normalization, by default "default".
            Options are "default", "group_norm_masked", or "layer_norm".
        conv_bias : bool, optional
            If True, adds a learnable bias to the convolutional layers, by default False.
        """
        super().__init__()

        assert mode in {"default", "group_norm_masked", "layer_norm"}
        self.mode = mode

        def block(
            n_in,
            n_out,
            k,
            stride,
            is_layer_norm=False,
            is_group_norm=False,
            conv_bias=False,
        ) -> nn.Sequential:
            """
            Create a convolutional block with optional normalization and activation.
            Parameters
            ----------
            n_in : int
                Number of input channels.
            n_out : int
                Number of output channels.
            k : int
                Size of the convolution kernel.
            stride : int
                Stride of the convolution.
            is_layer_norm : bool, optional
                If True, applies layer normalization after the convolution, by default False.
            is_group_norm : bool, optional
                If True, applies group normalization after the convolution, by default False.
            conv_bias : bool, optional
                If True, adds a learnable bias to the convolution, by default False.
            Returns
            -------
            nn.Sequential
                A sequential container with the convolutional layer, normalization, and activation.
            """
            def make_conv() -> nn.Conv1d:
                """
                Create a convolutional layer with the specified parameters.
                Returns
                -------
                nn.Conv1d
                    A 1D convolutional layer with the specified parameters.
                """
                conv = nn.Conv1d(
                    n_in, n_out, k, stride=stride, bias=conv_bias)
                nn.init.kaiming_normal_(conv.weight)

                return conv

            class SequentialMasked(nn.Sequential):
                """
                Create a sequential container with masked inputs.
                """

                def forward(self, inputs, mask) -> torch.Tensor:
                    """
                    Forward pass for the sequential container with masked inputs.
                    Parameters
                    ----------
                    inputs : torch.Tensor
                        Input tensor of shape (B, C, T).
                    mask : torch.Tensor
                        Mask tensor of shape (B, 1, 1, T).
                    Returns
                    -------
                    torch.Tensor
                        Output tensor after applying the convolutional layers.
                    """
                    inputs = self._modules['0'](inputs)
                    inputs = self._modules['1'](inputs)
                    inputs = self._modules['2'](inputs, mask)
                    inputs = self._modules['3'](inputs)
                    return inputs

            assert (
                is_layer_norm and is_group_norm
            ) is False, "layer norm and group norm are exclusive"

            if is_layer_norm:
                return nn.Sequential(
                    make_conv(),
                    nn.Dropout(p=dropout),
                    nn.Sequential(
                        TransposeLast(),
                        Fp32LayerNorm(dim, elementwise_affine=True),
                        TransposeLast(),
                    ),
                    nn.GELU(),
                )
            elif is_group_norm:
                if mode == "default":
                    return nn.Sequential(
                        make_conv(),
                        nn.Dropout(p=dropout),
                        Fp32GroupNorm(dim, dim, affine=True),
                        nn.GELU(),
                    )
                elif mode == "group_norm_masked":
                    return SequentialMasked(
                        make_conv(),
                        nn.Dropout(p=dropout),
                        GroupNormMasked(dim, dim, affine=True),
                        nn.GELU(),
                    )
            else:
                return nn.Sequential(make_conv(), nn.Dropout(p=dropout), nn.GELU())

        in_d = 1
        self.conv_layers = nn.ModuleList()
        for i, cl in enumerate(conv_layers):
            assert len(cl) == 3, "invalid conv definition: " + str(cl)
            (dim, k, stride) = cl
            if i == 0:
                self.cl = cl
            self.conv_layers.append(
                block(
                    in_d,
                    dim,
                    k,
                    stride,
                    is_layer_norm=mode == "layer_norm",
                    is_group_norm=(
                        mode == "default"
                        or mode == "group_norm_masked"
                    ) and i == 0,
                    conv_bias=conv_bias,
                )
            )
            in_d = dim

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the ConvFeatureExtractionModel.
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T), where:
            - B is the batch size,
            - T is the sequence length.
        padding_mask : torch.Tensor
            Mask tensor of shape (B, T).
        Returns
        -------
        torch.Tensor
            Output tensor after applying the convolutional layers.
        """

        # BxT -> BxCxT
        x = x.unsqueeze(1)

        for i, conv in enumerate(self.conv_layers):
            if i == 0:
                if self.mode == "group_norm_masked":
                    if padding_mask is not None:
                        _, k, stride = self.cl
                        lengths_org = (~padding_mask).long().sum(dim=1)
                        lengths = torch.floor(
                            ((lengths_org - k) / stride) + 1).long()
                        padding_mask = (
                            ~lengths_to_padding_mask(lengths)).long()
                    x = conv(x, padding_mask)  # padding_mask is numeric
                else:
                    x = conv(x)
            else:
                x = conv(x)

        return x


class TransformerEncoder_1(nn.Module):
    """
    Implements a Transformer Encoder used in BERT/XLM style pre-trained
    models.
    This encoder consists of a series of Transformer layers, each
    containing multi-head self-attention and feed-forward networks.
    """

    def __init__(self, args):
        """
        Initialize the TransformerEncoder_1.
        Parameters
        ----------
        args : Namespace
            Arguments containing the configuration for the encoder.
        """
        super().__init__()

        self.dropout = args.dropout
        self.embedding_dim = args.encoder_embed_dim

        self.pos_conv = nn.Conv1d(
            self.embedding_dim,
            self.embedding_dim,
            kernel_size=args.conv_pos,
            padding=args.conv_pos // 2,
            groups=args.conv_pos_groups,
        )

        dropout = 0
        std = math.sqrt((4 * (1.0 - dropout)) /
                        (args.conv_pos * self.embedding_dim))
        nn.init.normal_(self.pos_conv.weight, mean=0, std=std)
        nn.init.constant_(self.pos_conv.bias, 0)
        self.pos_conv = nn.utils.parametrizations.weight_norm(
            self.pos_conv, name="weight", dim=2)
        self.pos_conv = nn.Sequential(
            self.pos_conv, SamePad(args.conv_pos), nn.GELU()
        )

        if isinstance(args.encoder_ffn_embed_dim, list):
            self.layers = nn.ModuleList(
                [
                    TransformerSentenceEncoderLayer(
                        embedding_dim=self.embedding_dim,
                        ffn_embedding_dim=args.encoder_ffn_embed_dim[i],
                        num_attention_heads=args.encoder_attention_heads[i],
                        dropout=self.dropout,
                        attention_dropout=args.attention_dropout,
                        activation_dropout=args.activation_dropout,
                        activation_fn=args.activation_fn,
                        layer_norm_first=args.layer_norm_first,
                    )
                    for i, _ in enumerate(range(args.encoder_layers))
                ]
            )
        else:
            self.layers = nn.ModuleList(
                [
                    TransformerSentenceEncoderLayer(
                        embedding_dim=self.embedding_dim,
                        ffn_embedding_dim=args.encoder_ffn_embed_dim,
                        num_attention_heads=args.encoder_attention_heads,
                        dropout=self.dropout,
                        attention_dropout=args.attention_dropout,
                        activation_dropout=args.activation_dropout,
                        activation_fn=args.activation_fn,
                        layer_norm_first=args.layer_norm_first,
                    )
                    for _ in range(args.encoder_layers)
                ]
            )

        for _ in range(args.encoder_layers_1):
            self.layers.append(
                TransformerSentenceEncoderLayer_1(
                    embedding_dim=self.embedding_dim,
                    ffn_embedding_dim=args.encoder_ffn_embed_dim,
                    num_attention_heads=args.encoder_attention_heads,
                    dropout=self.dropout,
                    attention_dropout=args.attention_dropout,
                    activation_dropout=args.activation_dropout,
                    activation_fn=args.activation_fn,
                    layer_norm_first=args.layer_norm_first,
                )
            )

        self.layer_norm_first = args.layer_norm_first
        self.layer_norm = nn.LayerNorm(self.embedding_dim)
        if args.encoder_layers_1 > 0:
            # self.cond_layer_norm = CondLayerNorm(self.embedding_dim) # Original ver. spk_emb dim is 256.
            self.cond_layer_norm = CondLayerNorm(
                self.embedding_dim, dim_spk=512)  # Modified ver. for xvector
        self.layerdrop = args.encoder_layerdrop
        self.num_layers = args.encoder_layers
        self.encoder_ffn_embed_dim = args.encoder_ffn_embed_dim  # defined for forward

        self.apply(init_bert_params)

    def forward(self, x, spk_emb, padding_mask=None, layer=None, tap=False):
        """
        Forward pass for the TransformerEncoder_1.
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T, C), where:
            - B is the batch size,
            - T is the sequence length,
            - C is the number of channels.
        spk_emb : torch.Tensor
            Speaker embedding tensor of shape (B, C).
        padding_mask : torch.Tensor, optional
            Mask tensor of shape (B, T), by default None.
        layer : int, optional
            Layer index to extract features from, by default None.
        tap : bool, optional
            If True, returns intermediate layer results, by default False.
        Returns
        -------
        Tuple[torch.Tensor, List[torch.Tensor]]
            Tuple containing the output tensor and a list of intermediate layer results.
        """
        x, layer_results = self.extract_features(
            x, spk_emb, padding_mask, layer, tap)

        if self.layer_norm_first and layer is None:
            if self.args.encoder_layers_1 > 0:
                x = self.cond_layer_norm(x, spk_emb)
            else:
                x = self.layer_norm(x)

        return x, layer_results

    def extract_features(
            self,
            x: torch.Tensor,
            spk_emb: torch.Tensor,
            padding_mask=None,
            tgt_layer=None,
            tap=False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Extract features from the input tensor using the Transformer layers.
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T, C), where:
            - B is the batch size,
            - T is the sequence length,
            - C is the number of channels.
        spk_emb : torch.Tensor
            Speaker embedding tensor of shape (B, C).
        padding_mask : torch.Tensor, optional
            Mask tensor of shape (B, T), by default None.
        tgt_layer : int, optional
            Layer index to extract features from, by default None.
        tap : bool, optional
            If True, returns intermediate layer results, by default False.
        Returns
        -------
        Tuple[torch.Tensor, List[torch.Tensor]]
            Tuple containing the output tensor and a list of intermediate layer results.
        """
        if not self.training and tgt_layer is not None:
            assert tgt_layer >= 0 and tgt_layer < len(self.layers)

        if padding_mask is not None:
            x = index_put(x, padding_mask, 0)

        x_conv = self.pos_conv(x.transpose(1, 2))
        x_conv = x_conv.transpose(1, 2)
        x = x + x_conv

        # B x T x C -> T x B x C
        x = x.transpose(0, 1)

        if not self.layer_norm_first:
            x = self.layer_norm(x)

        x = F.dropout(x, p=self.dropout, training=self.training)

        layer_results = []
        r = None
        for i, layer in enumerate(self.layers):
            dropout_probability = np.random.random()
            if (
                (not self.training or (dropout_probability > self.layerdrop))
                and i < self.num_layers
                and isinstance(self.encoder_ffn_embed_dim, int)
            ):
                x, z = layer(x, self_attn_padding_mask=padding_mask,
                             need_weights=False)
                if tgt_layer is not None or tap:
                    layer_results.append(x.transpose(0, 1))
            elif (
                i < self.num_layers
                and not isinstance(self.encoder_ffn_embed_dim, int)
            ):
                x, z = layer(x, self_attn_padding_mask=padding_mask,
                             need_weights=False)
                if tgt_layer is not None or tap:
                    layer_results.append(x.transpose(0, 1))
            if i >= self.num_layers:
                x, z = layer(
                    x, spk_emb, self_attn_padding_mask=padding_mask, need_weights=False)
            if i == tgt_layer:
                r = x
                break

        if r is not None:
            x = r

        # T x B x C -> B x T x C
        x = x.transpose(0, 1)

        return x, layer_results


class TransformerSentenceEncoderLayer_1(nn.Module):
    """
    Implements a Transformer Encoder Layer used in BERT/XLM style pre-trained
    models.
    """

    def __init__(
        self,
        embedding_dim: float = 768,
        ffn_embedding_dim: float = 3072,
        num_attention_heads: float = 8,
        dropout: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        activation_fn: str = "relu",
        layer_norm_first: bool = False,
    ) -> None:
        """
        Initialize the TransformerSentenceEncoderLayer_1.
        Parameters
        ----------
        embedding_dim : float, optional
            Embedding dimension, by default 768.
        ffn_embedding_dim : float, optional
            Feed-forward network embedding dimension, by default 3072.
        num_attention_heads : float, optional
            Number of attention heads, by default 8.
        dropout : float, optional
            Dropout probability, by default 0.1.
        attention_dropout : float, optional
            Attention dropout probability, by default 0.1.
        activation_dropout : float, optional
            Activation dropout probability, by default 0.1.
        activation_fn : str, optional
            Activation function, by default "relu".
        layer_norm_first : bool, optional
            If True, applies layer normalization before the self-attention and
            feed-forward layers, by default False.
        """

        super().__init__()
        # Initialize parameters
        self.embedding_dim = embedding_dim
        self.dropout = dropout
        self.activation_dropout = activation_dropout

        # Initialize blocks
        self.activation_fn = get_activation_fn(activation_fn)
        self.self_attn = MultiheadAttention(
            self.embedding_dim,
            num_attention_heads,
            dropout=attention_dropout,
            self_attention=True,
        )

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(self.activation_dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.layer_norm_first = layer_norm_first

        # layer norm associated with the self attention layer
        # self.self_attn_layer_norm = CondLayerNorm(self.embedding_dim, dim_spk=256)  # Original ver. spk_emb dim is 256.
        self.self_attn_layer_norm = CondLayerNorm(
            self.embedding_dim, dim_spk=512)  # Modified ver. for xvector
        self.fc1 = nn.Linear(self.embedding_dim, ffn_embedding_dim)
        self.fc2 = nn.Linear(ffn_embedding_dim, self.embedding_dim)

        # layer norm associated with the position wise feed-forward NN
        # self.final_layer_norm = CondLayerNorm(self.embedding_dim, dim_spk=256)  # Original ver. spk_emb dim is 256.
        self.final_layer_norm = CondLayerNorm(
            self.embedding_dim, dim_spk=512)  # Modified ver. for xvector

    def forward(
        self,
        x: torch.Tensor,
        emb: torch.Tensor,
        self_attn_mask: torch.Tensor = None,
        self_attn_padding_mask: torch.Tensor = None,
        need_weights: bool = False,
        att_args=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        LayerNorm is applied either before or after the self-attention/ffn
        modules similar to the original Transformer implementation.
        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T, C), where:
            - B is the batch size,
            - T is the sequence length,
            - C is the number of channels.
        emb : torch.Tensor
            Embedding tensor of shape (B, C).
        self_attn_mask : torch.Tensor, optional
            Mask tensor for self-attention, by default None.
        self_attn_padding_mask : torch.Tensor, optional
            Padding mask tensor, by default None.
        need_weights : bool, optional
            Whether to return attention weights, by default False.
        att_args : Any, optional
            Additional arguments for attention, by default None.
        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor]
            Tuple containing the output tensor and attention weights.
        """
        residual = x

        if self.layer_norm_first:
            x = self.self_attn_layer_norm(x, emb)
            x, attn = self.self_attn(
                query=x,
                key=x,
                value=x,
                key_padding_mask=self_attn_padding_mask,
                attn_mask=self_attn_mask,
            )
            x = self.dropout1(x)
            x = residual + x

            residual = x
            x = self.final_layer_norm(x, emb)
            x = self.activation_fn(self.fc1(x))
            x = self.dropout2(x)
            x = self.fc2(x)
            x = self.dropout3(x)
            x = residual + x
        else:
            x, attn = self.self_attn(
                query=x,
                key=x,
                value=x,
                key_padding_mask=self_attn_padding_mask,
            )

            x = self.dropout1(x)
            x = residual + x

            x = self.self_attn_layer_norm(x, emb)

            residual = x
            x = self.activation_fn(self.fc1(x))
            x = self.dropout2(x)
            x = self.fc2(x)
            x = self.dropout3(x)
            x = residual + x
            x = self.final_layer_norm(x, emb)

        return x, attn


if __name__ == "__main__":
    # Example usage for ConvFeatureExtractionModel
    torch.manual_seed(42)
    # conv_layers = [(64, 3, 2), (128, 3, 2)]
    conv_layers = eval("[(512,10,5)] + [(512,3,2)] * 4 + [(512,2,2)] * 2")
    model = ConvFeatureExtractionModel(conv_layers)
    x = torch.randn(10, 16000)  # Example input
    print(x)
    padding_mask = torch.zeros(10, 800)  # Example padding mask
    output = model(x, padding_mask)
    print("ConvFeatureExtractionModel output shape:", output.shape)
    print(model)

    # Example usage for TransformerSentenceEncoderLayer_1
    from contentvecjp.configs import ContentvecConfig
    args = ContentvecConfig()

    transformer_model = TransformerEncoder_1(args)
    print(transformer_model)
    # Example input (batch_size, seq_len, embed_dim)
    x = torch.randn(10, 100, 768)
    spk_emb = torch.randn(10, 512)  # Example speaker embedding
    # padding_mask = torch.zeros(10, 100).bool()  # Example padding mask
    padding_mask = torch.zeros(10, 100).bool()  # Example padding mask
    print(padding_mask.size())
    output, layer_results = transformer_model(x, spk_emb, padding_mask)
    print("TransformerEncoder_1 output shape:", output.shape)
    # print(output)
    print(output.max(), output.min())
