"""
Downstream models for sequence prediction tasks.

RNN Encoder is adapted from s3prl (https://github.com/s3prl/s3prl)
licenced under the Apache 2.0 License found in the
https://github.com/s3prl/s3prl/blob/main/LICENSE.

Copyright (c) 2025 Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence
)
from contentvecjp.models import ContentvecModel
from typing import Tuple, List
import torch
import torch.nn as nn
from transformers import AutoFeatureExtractor, AutoModel
from contentvecjp.configs import ContentvecConfig


class EncoderWrapper(nn.Module):
    """
    Wrapper around a ContentVec checkpoint.
    """

    def __init__(
        self,
        model_name: str,
        ckpt_path: str,
        device: str = "cuda"
    ):
        super().__init__()
        self.model_name = model_name.lower()
        self.encoder_dim = 768
        if self.model_name == "contentvecjp":
            print(f"[ContentVec] Loading checkpoint from: {ckpt_path}")
            assert ckpt_path != "", "Please provide checkpoint path."
            ckpt = torch.load(
                ckpt_path,
                map_location="cpu",
                weights_only=False
            )
            state_dict = ckpt["state_dict"]
            cfg = ContentvecConfig(**ckpt["config"])
            model = ContentvecModel(cfg)
            model.load_state_dict(state_dict, strict=True)
            model.eval()
            self.model = model
        elif self.model_name == "hubert-jp":
            model_card = "imprt/kushinada-hubert-base"
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(
                model_card
            )
            self.model = AutoModel.from_pretrained(model_card)
        else:
            raise ValueError(
                f"Unsupported model_name: {self.model_name}"
            )

        self.device_name = device

    def _forward_hubert_jp(
        self,
        wav: torch.Tensor,
        sr: int
    ) -> torch.Tensor:
        """
        Forward pass through HuBERT-JP model.

        Parameters
        ----------
        wav : torch.Tensor
            Input waveform of shape (B, T) or (T,).
        sr : int
            Sampling rate.

        Returns
        -------
        torch.Tensor
            Features of shape (B, T', D).
        """
        batch_processing = wav.dim() == 2
        if not batch_processing:
            wav = wav.unsqueeze(0)

        all_feats = []
        for i in range(wav.shape[0]):
            inputs = self.feature_extractor(
                wav[i].cpu().numpy(),
                return_tensors="pt",
                sampling_rate=sr,
            )
            inputs = {
                k: v.to(self.device_name) for k, v in inputs.items()
            }
            with torch.inference_mode():
                outputs = self.model(
                    **inputs,
                    output_hidden_states=True
                )
                hidden_states = outputs.hidden_states
                feat = hidden_states[-1]
            all_feats.append(feat)

        feat = torch.cat(all_feats, dim=0)
        return feat

    def _forward_contentvec(self, wav: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through ContentVec model.

        Parameters
        ----------
        wav : torch.Tensor
            Input waveform of shape (B, T).

        Returns
        -------
        torch.Tensor
            Features of shape (B, T', D).
        """
        with torch.inference_mode():
            feat = self.model.extract_features(wav, output_layer=12)[0]
        return feat

    def forward(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        sr: int = 16000
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through encoder.

        Parameters
        ----------
        wav : torch.Tensor
            Input waveform of shape (B, T).
        wav_lens : torch.Tensor
            Waveform lengths in samples of shape (B,).
        sr : int, optional
            Sampling rate, by default 16000.

        Returns
        -------
        features : torch.Tensor
            Features of shape (B, T', D).
        feat_lens : torch.Tensor
            Feature lengths in frames of shape (B,).
        """
        downsample = 320
        wav = wav.to(self.device_name)
        if self.model_name == "hubert-jp":
            with torch.no_grad():
                feats = self._forward_hubert_jp(wav, sr)
        elif self.model_name == "contentvecjp":
            with torch.no_grad():
                feats = self._forward_contentvec(wav)

        B, Tprime, D = feats.shape
        feat_lens = torch.clamp(
            (wav_lens.float() / downsample).round().long(),
            max=Tprime
        )

        return feats, feat_lens


class RNNLayer(nn.Module):
    """
    RNN wrapper, includes time-downsampling.
    """

    def __init__(
        self,
        input_dim,
        module,
        bidirection,
        dim,
        dropout,
        layer_norm,
        sample_rate,
        proj
    ):
        super(RNNLayer, self).__init__()
        rnn_out_dim = 2 * dim if bidirection else dim
        self.out_dim = rnn_out_dim
        self.dropout = dropout
        self.layer_norm = layer_norm
        self.sample_rate = sample_rate
        self.proj = proj

        self.layer = getattr(nn, module.upper())(
            input_dim,
            dim,
            bidirectional=bidirection,
            num_layers=1,
            batch_first=True
        )

        if self.layer_norm:
            self.ln = nn.LayerNorm(rnn_out_dim)
        if self.dropout > 0:
            self.dp = nn.Dropout(p=dropout)

        if self.proj:
            self.pj = nn.Linear(rnn_out_dim, rnn_out_dim)

    def forward(self, input_x, x_len):
        """
        Forward pass through RNN layer.

        Parameters
        ----------
        input_x : torch.Tensor
            Input tensor of shape (B, T, D).
        x_len : torch.Tensor
            Sequence lengths of shape (B,).

        Returns
        -------
        output : torch.Tensor
            Output tensor of shape (B, T', D').
        x_len : torch.Tensor
            Updated sequence lengths of shape (B,).
        """
        if not self.training:
            self.layer.flatten_parameters()

        input_x = pack_padded_sequence(
            input_x,
            x_len.cpu(),
            batch_first=True,
            enforce_sorted=False
        )
        output, _ = self.layer(input_x)
        output, x_len = pad_packed_sequence(output, batch_first=True)

        if self.layer_norm:
            output = self.ln(output)
        if self.dropout > 0:
            output = self.dp(output)

        if self.sample_rate > 1:
            output, x_len = downsample(
                output,
                x_len,
                self.sample_rate,
                'drop'
            )

        if self.proj:
            output = torch.tanh(self.pj(output))

        return output, x_len


class RNNs(nn.Module):
    """
    Multi-layer RNN module.
    """

    def __init__(
        self,
        input_size,
        output_size,
        upstream_rate,
        module,
        bidirection,
        dim,
        dropout,
        layer_norm,
        proj,
        sample_rate,
        sample_style,
        total_rate=320,
    ):
        super(RNNs, self).__init__()
        latest_size = input_size

        self.sample_rate = (
            1 if total_rate == -1
            else round(total_rate / upstream_rate)
        )
        self.sample_style = sample_style
        if sample_style == 'concat':
            latest_size *= self.sample_rate

        self.rnns = nn.ModuleList()
        for i in range(len(dim)):
            rnn_layer = RNNLayer(
                latest_size,
                module,
                bidirection,
                dim[i],
                dropout[i],
                layer_norm[i],
                sample_rate[i],
                proj[i],
            )
            self.rnns.append(rnn_layer)
            latest_size = rnn_layer.out_dim

        self.linear = nn.Linear(latest_size, output_size)

    def forward(self, x, x_len):
        """
        Forward pass through RNN layers.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (B, T, D).
        x_len : torch.IntTensor
            Sequence lengths of shape (B,).

        Returns
        -------
        logits : torch.Tensor
            Output logits of shape (B, T', V).
        x_len : torch.IntTensor
            Updated sequence lengths of shape (B,).
        """
        if self.sample_rate > 1:
            x, x_len = downsample(
                x,
                x_len,
                self.sample_rate,
                self.sample_style
            )

        for rnn in self.rnns:
            x, x_len = rnn(x, x_len)

        logits = self.linear(x)
        return logits, x_len


class EncoderCTCModel(nn.Module):
    """
    Encoder with CTC head for sequence prediction.
    """

    def __init__(
        self,
        encoder: EncoderWrapper,
        vocab_size: int = 256,
        module: str = "lstm",
        hidden_sizes: List[int] = [1024, 1024, 1024],
        dropout: List[float] = [0.2, 0.2, 0.2],
        layer_norm: List[bool] = [True, True, True],
        proj: List[bool] = [True, True, True],
        sample_rate: List[int] = [1, 1, 1],
        sample_style: str = "concat",
        bidirectional: bool = True,
        device: str = "cuda",
    ):
        super().__init__()
        self.encoder = encoder
        self.device_name = device

        for p in self.encoder.parameters():
            p.requires_grad = False

        input_dim = self.encoder.encoder_dim
        self.rnn = RNNs(
            input_size=input_dim,
            output_size=vocab_size,
            upstream_rate=320,
            module=module,
            bidirection=bidirectional,
            dim=hidden_sizes,
            dropout=dropout,
            layer_norm=layer_norm,
            proj=proj,
            sample_rate=sample_rate,
            sample_style=sample_style,
        )

    def forward(
        self,
        wav: torch.Tensor,
        wav_lens: torch.Tensor,
        sr: int = 16000
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through encoder and RNN.

        Parameters
        ----------
        wav : torch.Tensor
            Input waveform of shape (B, T).
        wav_lens : torch.Tensor
            Waveform lengths in samples of shape (B,).
        sr : int, optional
            Sampling rate, by default 16000.

        Returns
        -------
        logits : torch.Tensor
            Output logits of shape (B, T', V).
        logit_lens : torch.Tensor
            Output lengths in frames of shape (B,).
        """
        feats, feat_lens = self.encoder(wav, wav_lens, sr)
        feats = feats.to(self.device_name)

        self.rnn.to(self.device_name)

        logits, feat_lens = self.rnn(feats, feat_lens)

        return logits, feat_lens


def downsample(x, x_len, sample_rate, sample_style):
    """
    Downsample input tensor.

    Parameters
    ----------
    x : torch.Tensor
        Input tensor of shape (B, T, D).
    x_len : torch.Tensor
        Sequence lengths of shape (B,).
    sample_rate : int
        Downsampling rate.
    sample_style : str
        Downsampling style ('drop' or 'concat').

    Returns
    -------
    x : torch.Tensor
        Downsampled tensor.
    x_len : torch.Tensor
        Updated sequence lengths.
    """
    batch_size, timestep, feature_dim = x.shape
    x_len = x_len // sample_rate

    if sample_style == 'drop':
        x = x[:, ::sample_rate, :].contiguous()
    elif sample_style == 'concat':
        if timestep % sample_rate != 0:
            x = x[:, :-(timestep % sample_rate), :]
        x = x.contiguous().view(
            batch_size,
            int(timestep / sample_rate),
            feature_dim * sample_rate
        )
    else:
        raise NotImplementedError

    return x, x_len
