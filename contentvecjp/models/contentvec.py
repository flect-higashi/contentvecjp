"""
ContentVec model definition.
Adopted and modified from ContentVec https://github.com/auspicious3000/contentvec,
licenced under the MIT licence found in the
https://github.com/auspicious3000/contentvec/blob/main/LICENSE.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from contentvecjp.models.wav2vec2_1 import (
    ConvFeatureExtractionModel,
    TransformerEncoder_1,
)
from contentvecjp.modules import GradMultiply

from contentvecjp.utils import (
    index_put,
    lengths_to_padding_mask,
    buffered_arange,
    compute_mask_indices,
    Dictionary,
)

from contentvecjp.configs import (
    ContentvecConfig,
    ContentvecPretrainingConfig,
)

logger = logging.getLogger(__name__)


class ContentvecModel(nn.Module):
    def __init__(
        self,
        cfg: ContentvecConfig,
        task_cfg: ContentvecPretrainingConfig = None,
        dictionaries: List[Dictionary] = None,
    ) -> None:
        """
        Initialize the ContentvecModel.

        Parameters
        ----------
        cfg : ContentvecConfig
            Configuration object containing model hyperparameters and settings.
        task_cfg : ContentvecPretrainingConfig
            Configuration object for pretraining tasks, including sample rate and label rate.
        dictionaries : List[Dictionary]
            List of Dictionary objects representing label vocabularies for the model.

        Notes
        -----
        This constructor sets up the feature extraction layers, masking parameters, dropout layers,
        contrastive loss parameters, transformer encoder, target projection, and label embeddings.
        It also handles cases where dictionaries may be missing (e.g., during fine-tuning).
        """
        super().__init__()
        logger.info(f"ContentvecModel Config: {cfg}")

        # Feature extraction layers
        feature_enc_layers = eval(cfg.conv_feature_layers)
        self.embed = feature_enc_layers[-1][0]
        self.encoder_embed_dim = cfg.encoder_embed_dim

        self.feature_extractor = ConvFeatureExtractionModel(
            conv_layers=feature_enc_layers,
            dropout=0.0,
            mode=cfg.extractor_mode,
            conv_bias=cfg.conv_bias,
        )

        self.post_extract_proj = (
            nn.Linear(self.embed, cfg.encoder_embed_dim)
            if self.embed != self.encoder_embed_dim
            else None
        )

        # Masking parameters
        self.mask_prob = cfg.mask_prob
        self.mask_selection = cfg.mask_selection
        self.mask_other = cfg.mask_other
        self.mask_length = cfg.mask_length
        self.no_mask_overlap = cfg.no_mask_overlap
        self.mask_min_space = cfg.mask_min_space

        self.mask_channel_prob = cfg.mask_channel_prob
        self.mask_channel_selection = cfg.mask_channel_selection
        self.mask_channel_other = cfg.mask_channel_other
        self.mask_channel_length = cfg.mask_channel_length
        self.no_mask_channel_overlap = cfg.no_mask_channel_overlap
        self.mask_channel_min_space = cfg.mask_channel_min_space

        # Dropouts
        self.dropout_input = nn.Dropout(cfg.dropout_input)
        self.dropout_features = nn.Dropout(cfg.dropout_features)

        # Contrastive loss parameters
        self.feature_grad_mult = cfg.feature_grad_mult
        self.logit_temp = cfg.logit_temp
        self.logit_temp_ctr = cfg.logit_temp_ctr
        self.ctr_layers = cfg.ctr_layers
        self.skip_masked = cfg.skip_masked
        self.skip_nomask = cfg.skip_nomask

        self.n_negatives = cfg.num_negatives
        self.cross_sample_negatives = cfg.cross_sample_negatives

        final_dim = (
            cfg.final_dim if cfg.final_dim > 0 else cfg.encoder_embed_dim
        )

        # Mask embedding
        self.mask_emb = nn.Parameter(
            torch.FloatTensor(cfg.encoder_embed_dim).uniform_()
        )

        # Transformer encoder
        self.encoder = TransformerEncoder_1(cfg)
        self.layer_norm = nn.LayerNorm(self.embed)

        # Target projection
        self.target_glu = None
        if cfg.target_glu:
            self.target_glu = nn.Sequential(
                nn.Linear(final_dim, final_dim * 2), nn.GLU()
            )

        self.untie_final_proj = cfg.untie_final_proj

        if cfg.remove_unused_parameters:
            self.remove_pretraining_modules()
        elif task_cfg is not None and dictionaries is not None:
            # Label embeddings
            feature_ds_rate = np.prod([s for _, _, s in feature_enc_layers])
            try:
                self.feat2tar_ratio = (
                    cfg.label_rate * feature_ds_rate / task_cfg.sample_rate
                )
            except AttributeError:
                self.feat2tar_ratio = (
                    cfg.label_rate * feature_ds_rate / task_cfg["sample_rate"]
                )
            if any([d is None for d in dictionaries]):
                logger.info(
                    "cannot find dictionary. assume will be used for fine-tuning"
                )
            else:
                self.num_classes = [len(d) for d in dictionaries]
                self.label_embs_concat = nn.Parameter(
                    torch.FloatTensor(sum(self.num_classes), final_dim)
                )
                nn.init.uniform_(self.label_embs_concat)
            if self.untie_final_proj:
                self.final_proj = nn.Linear(
                    cfg.encoder_embed_dim, final_dim * len(dictionaries)
                )
            else:
                self.final_proj = nn.Linear(
                    cfg.encoder_embed_dim, final_dim)
            self.layer_proj = nn.Linear(cfg.encoder_embed_dim, final_dim)
        else:
            raise AssertionError(
                "Invalid configuration. Check the model configuration.")

    def get_mask(
        self,
        B: int,
        T: int,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> np.ndarray:
        """
        Generate mask indices for input sequences based on masking probability and configuration.

        Parameters
        ----------
        B : int
            Batch size, i.e., the number of sequences in the batch.
        T : int
            Sequence length, i.e., the number of time steps in each sequence.
        padding_mask : torch.Tensor or None
            Boolean mask indicating padded positions in the input sequences. Shape: (B, T).

        Returns
        -------
        mask_indices : np.ndarray or None
            Boolean array of shape (B, T) indicating masked positions, or None if masking is disabled.

        Notes
        -----
        - Masking is applied only if `self.mask_prob > 0`.
        - The function asserts that `self.mask_channel_prob == 0`.
        - Additional masking parameters are taken from the instance attributes.
        """
        if self.mask_prob > 0:
            mask_indices = compute_mask_indices(
                (B, T),
                padding_mask,
                self.mask_prob,
                self.mask_length,
                self.mask_selection,
                self.mask_other,
                min_masks=2,
                no_overlap=self.no_mask_overlap,
                min_space=self.mask_min_space,
            )
            # mask_indices = torch.from_numpy(mask_indices).to(x.device)
            # x[mask_indices] = self.mask_emb
        else:
            mask_indices = None

        assert self.mask_channel_prob == 0

        return mask_indices

    def sample_negatives(
        self,
        y: torch.Tensor,
        num: int,
            padding_count: int | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Samples negative examples for contrastive learning from the input tensor.

        Parameters
        ----------
        y : torch.Tensor
            Input tensor of shape (batch_size, time_steps, feature_size).
        num : int
            Number of negative samples to draw per time step.
        padding_count : int, optional
            Number of padding time steps to exclude from sampling. Defaults to None.

        Returns
        -------
        negs : torch.Tensor
            Negative samples tensor of shape
            (n_negatives + cross_sample_negatives, batch_size, num, feature_size).
        neg_idxs : torch.Tensor
            Indices of the sampled negatives.

        Notes
        -----
        - If both `self.n_negatives` and `self.cross_sample_negatives` are zero, returns an empty tensor.
        - If `padding_count` is specified, excludes the last `padding_count` time steps from negative sampling.
        - Negative samples are drawn both within the same sample (in-batch) and across samples (cross-batch),
          depending on the values of `self.n_negatives` and `self.cross_sample_negatives`.
        """

        if self.n_negatives == 0 and self.cross_sample_negatives == 0:
            return y.new(0)

        bsz, tsz, fsz = y.shape
        y = y.view(-1, fsz)  # BTC => (BxT)C

        # FIXME: what happens if padding_count is specified?
        cross_high = tsz * bsz
        high = tsz - (padding_count or 0)
        with torch.no_grad():
            assert high > 1, f"{bsz,tsz,fsz}"

            if self.n_negatives > 0:
                tszs = (
                    buffered_arange(num)
                    .unsqueeze(-1)
                    .expand(-1, self.n_negatives)
                    .flatten()
                )

                neg_idxs = torch.randint(
                    low=0, high=high - 1, size=(bsz, self.n_negatives * num)
                )
                neg_idxs[neg_idxs >= tszs] += 1

            if self.cross_sample_negatives > 0:
                tszs = (
                    buffered_arange(num)
                    .unsqueeze(-1)
                    .expand(-1, self.cross_sample_negatives)
                    .flatten()
                )

                cross_neg_idxs = torch.randint(
                    low=0,
                    high=cross_high - 1,
                    size=(bsz, self.cross_sample_negatives * num),
                )
                cross_neg_idxs[cross_neg_idxs >= tszs] += 1

        if self.n_negatives > 0:
            neg_idxs = neg_idxs + (torch.arange(bsz).unsqueeze(1) * high)
        else:
            neg_idxs = cross_neg_idxs

        if self.cross_sample_negatives > 0 and self.n_negatives > 0:
            neg_idxs = torch.cat([neg_idxs, cross_neg_idxs], dim=1)

        negs = y[neg_idxs.view(-1)]
        negs = negs.view(
            bsz, num, self.n_negatives + self.cross_sample_negatives, fsz
        ).permute(
            2, 0, 1, 3
        )  # to NxBxTxC
        return negs, neg_idxs

    def compute_sim(self, x: torch.Tensor, y: torch.Tensor, negatives: torch.Tensor) -> torch.Tensor:
        """
        Computes the cosine similarity logits between an input tensor and target tensors, including negatives.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor for which similarity is computed.
        y : torch.Tensor
            The positive target tensor.
        negatives : torch.Tensor
            A tensor containing negative samples.

        Returns
        -------
        logits : torch.Tensor
            The computed logits representing cosine similarities between `x` and the concatenated targets,
            scaled by the temperature parameter. If any negative sample is identical to the positive target,
            its logit is set to negative infinity.
        """

        neg_is_pos = (y == negatives).all(-1)
        y = y.unsqueeze(0)
        targets = torch.cat([y, negatives], dim=0)

        logits = torch.cosine_similarity(
            x.float(), targets.float(), dim=-1).type_as(x)

        logits = logits / self.logit_temp_ctr

        if neg_is_pos.any():
            if not hasattr(self, "_inftensor"):
                self._inftensor = float("-inf")
            logits[1:] = index_put(logits[1:], neg_is_pos, self._inftensor)

        return logits

    def compute_nce(self, x: torch.Tensor, pos: torch.Tensor, negs: torch.Tensor) -> torch.Tensor:
        """
        Computes Noise Contrastive Estimation (NCE) logits using cosine similarity.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor of shape (..., feature_dim), representing the anchor samples.
        pos : torch.Tensor
            The positive samples tensor of shape (..., feature_dim), corresponding to `x`.
        negs : torch.Tensor
            The negative samples tensor of shape (num_neg, ..., feature_dim), representing negative examples.

        Returns
        -------
        logits : torch.Tensor
            The computed logits of shape (..., num_neg + 1), where each row contains the similarity scores
            between an anchor and its positive and negative samples.

        Notes
        -----
        - Cosine similarity is used to compute similarity between the anchor and positive/negative samples.
        - Logits are scaled by the temperature parameter `self.logit_temp`.
        - If any negative sample is identical to the positive sample, its logit is set to negative infinity.
        """
        neg_is_pos = (pos == negs).all(-1)
        pos = pos.unsqueeze(0)
        targets = torch.cat([pos, negs], dim=0)

        logits = torch.cosine_similarity(
            x.float(), targets.float(), dim=-1
        ).type_as(x)
        logits /= self.logit_temp
        if neg_is_pos.any():
            logits[1:][neg_is_pos] = float("-inf")
        logits = logits.transpose(0, 1)  # (num_x, num_cls+1)
        return logits

    def forward_features(
        self,
        source: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Extracts features from the input source tensor using the feature extractor,
        optionally applying gradient scaling or disabling gradient computation.

        Parameters
        ----------
        source : torch.Tensor
            Input tensor containing the source data to extract features from.
        padding_mask : Optional[torch.Tensor], optional
            Optional mask tensor indicating padded elements in the source, by default None.

        Returns
        -------
        torch.Tensor
            Extracted feature tensor from the input source.
        """
        if self.feature_grad_mult > 0:
            features = self.feature_extractor(source, padding_mask)
            if self.feature_grad_mult != 1.0:
                features = GradMultiply.apply(features, self.feature_grad_mult)
        else:
            with torch.no_grad():
                features = self.feature_extractor(source, padding_mask)
        return features

    def forward_targets(
        self, features: torch.Tensor, target_list: List[torch.Tensor], padding_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Aligns feature tensors with their corresponding target tensors by trimming and indexing, ensuring temporal alignment.

        Parameters
        ----------
        features : torch.Tensor
            Input feature tensor of shape (batch_size, feature_dim, time_steps).
        target_list : List[torch.Tensor]
            List of target tensors, each of shape (batch_size, target_dim, target_time_steps).
        padding_mask : torch.Tensor
            Padding mask tensor of shape (batch_size, time_steps), indicating valid positions in the features.

        Returns
        -------
        features : torch.Tensor
            Trimmed feature tensor, temporally aligned with targets.
        target_list : List[torch.Tensor]
            List of temporally aligned target tensors.
        padding_mask : torch.Tensor
            Trimmed padding mask, aligned with the output features.
        """
        # Trim features to ensure labels exist and then get aligned labels
        feat_tsz = features.size(2)
        targ_tsz = min([t.size(1) for t in target_list])
        if self.feat2tar_ratio * feat_tsz > targ_tsz:
            feat_tsz = int(targ_tsz / self.feat2tar_ratio)
            features = features[..., :feat_tsz]
            padding_mask = padding_mask[:, :feat_tsz]
        target_inds = torch.arange(feat_tsz).float() * self.feat2tar_ratio
        target_list = [t[:, target_inds.long()] for t in target_list]
        return features, target_list, padding_mask

    def forward_padding_mask(
        self,
        features: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Computes a new padding mask for the input features after subsampling.

        The method calculates the effective sequence lengths after applying
        a subsampling operation, then generates a new padding mask based on
        these lengths. The calculation accounts for the conv feature
        extraction layers' downsampling.

        Parameters
        ----------
        features : torch.Tensor
            The input feature tensor of shape (batch_size, feature_dim, seq_len).
        padding_mask : torch.Tensor
            A boolean tensor of shape (batch_size, seq_len), where True indicates
            a padded (masked) position.

        Returns
        -------
        torch.Tensor
            A boolean tensor of shape (batch_size, new_seq_len) representing
            the updated padding mask after subsampling.
        """
        # Get the actual output sequence length from features
        actual_seq_len = features.size(2)

        # Calculate lengths based on original padding mask
        lengths_org = (~padding_mask).long().sum(dim=1)

        # Apply the same downsampling calculation as the conv layers
        # This should match the actual feature extraction downsampling
        lengths = (lengths_org - 400).div(320, rounding_mode='floor') + 1

        # Ensure lengths don't exceed actual sequence length
        lengths = torch.clamp(lengths, max=actual_seq_len)

        # Generate padding mask with the actual sequence length
        padding_mask = lengths_to_padding_mask(lengths)

        # If the generated mask is shorter than actual features, pad it
        if padding_mask.size(1) < actual_seq_len:
            batch_size = padding_mask.size(0)
            padding_extension = torch.ones(
                batch_size,
                actual_seq_len - padding_mask.size(1),
                dtype=padding_mask.dtype,
                device=padding_mask.device
            )
            padding_mask = torch.cat([padding_mask, padding_extension], dim=1)
        # If the generated mask is longer, truncate it
        elif padding_mask.size(1) > actual_seq_len:
            padding_mask = padding_mask[:, :actual_seq_len]

        return padding_mask

    def forward(
        self,
        source_1: torch.Tensor,
        source_2: torch.Tensor,
        spk_emb: torch.Tensor,
        target_list: Optional[List[torch.Tensor]] = None,
        padding_mask_1: Optional[torch.Tensor] = None,
        mask: bool = True,
        features_only: bool = False,
        output_layer: Optional[int] = None,
        tap: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for the model.

        This method processes two input sources, speaker embeddings, and optional target labels to produce model outputs for training or inference. It handles feature extraction, masking, encoding, and computes logits for contrastive and classification losses.

        Parameters
        ----------
        source_1 : torch.Tensor
            The first input tensor of shape (B, T, D), where B is batch size, T is sequence length, and D is feature dimension.
        source_2 : torch.Tensor
            The second input tensor of shape (B, T, D).
        spk_emb : torch.Tensor
            Speaker embedding tensor of shape (B, E), where E is the embedding dimension.
        target_list : Optional[List[torch.Tensor]], optional
            List of target label tensors, each of shape (B, T), by default None.
        padding_mask_1 : Optional[torch.Tensor], optional
            Boolean mask tensor indicating padded positions in source_1, shape (B, T), by default None.
        mask : bool, optional
            Whether to apply masking to the input features, by default True.
        features_only : bool, optional
            If True, only returns features without computing logits or losses, by default False.
        output_layer : Optional[int], optional
            If specified, extracts features from the given (1-based) encoder layer, by default None.
        tap : bool, optional
            Whether to use tap mechanism in the encoder, by default True.

        Returns
        -------
        Dict[str, torch.Tensor]
            A dictionary containing:
                - "logit_m_list": List of logits for masked positions (or None if skip_masked is True).
                - "logit_u_list": List of logits for unmasked positions (or None if skip_nomask is True).
                - "padding_mask": The final padding mask tensor.
                - "features_pen": Penalty term for features, used for regularization.
                - "score_list": List of contrastive scores from specified layers.
                - If features_only is True, returns "x", "padding_mask", and "features" instead.

        Notes
        -----
        - The method expects source_1 and source_2 to have the same shape and compatible padding masks.
        - Masking is applied to both sources if `mask` is True.
        - If `features_only` is True, the method skips loss and logits computation.
        """

        source = torch.cat((source_1, source_2), dim=0)
        padding_mask_2 = padding_mask_1.clone()
        padding_mask = torch.cat((padding_mask_1, padding_mask_2), dim=0)
        spk_emb = spk_emb.repeat(2, 1)

        features = self.forward_features(source, padding_mask)

        if padding_mask is not None:
            padding_mask = self.forward_padding_mask(features, padding_mask)

        if target_list is not None:
            features, target_list, padding_mask = self.forward_targets(
                features, target_list, padding_mask)
            for j, t in enumerate(target_list):
                target_list[j] = t.repeat(2, 1)

        features_pen = features.float().pow(2).mean()

        features = features.transpose(1, 2)
        features = self.layer_norm(features)
        # unmasked_features = features.clone()

        if self.post_extract_proj is not None:
            features = self.post_extract_proj(features)

        features = self.dropout_input(features)
        # unmasked_features = self.dropout_features(unmasked_features)

        if mask:
            B, T, _ = features.shape
            mask_indices = self.get_mask(
                B // 2, T, padding_mask_1)
            mask_indices = torch.from_numpy(mask_indices).to(features.device)
            mask_indices = mask_indices.repeat(2, 1)
            # features[mask_indices] = self.mask_emb
            features[mask_indices] = self.mask_emb.to(features.dtype)
            x = features
            # unmasked_indices = torch.logical_and(~padding_mask, ~mask_indices)
            unmasked_indices = ~mask_indices
        else:
            x = features
            mask_indices = None

        # feature: (B, T, D), float
        # target: (B, T), long
        # x: (B, T, D), float
        # padding_mask: (B, T), bool
        # mask_indices: (B, T), bool
        x, layer_results = self.encoder(
            x,
            spk_emb,
            padding_mask=padding_mask,
            layer=None if output_layer is None else output_layer - 1,
            tap=tap
        )

        if features_only:
            return {"x": x, "padding_mask": padding_mask, "features": features}

        # prepare contrastive loss
        score_list = []
        for ctr_layer in self.ctr_layers:
            # LAYER DROP??
            y = layer_results[max(ctr_layer, -len(layer_results))]
            y = y[unmasked_indices].view(y.size(0), -1, y.size(-1))
            y_1, y_2 = torch.split(y, B // 2, dim=0)
            y_1 = self.layer_proj(y_1)
            y_2 = self.layer_proj(y_2)

            negs_1, _ = self.sample_negatives(y_1, y_1.size(1))
            negs_2, _ = self.sample_negatives(y_2, y_2.size(1))
            z_1 = self.compute_sim(y_1, y_2, negs_1)
            z_2 = self.compute_sim(y_2, y_1, negs_2)
            z = torch.cat((z_1, z_2), dim=1)
            score_list.append(z)

        def _compute_pred(proj_x: torch.Tensor, target: torch.Tensor, label_embs: torch.Tensor) -> torch.Tensor:
            """
            Compute the prediction logits for a given set of projected inputs and target labels.

            This function selects the target label embeddings, optionally applies a gated linear unit (GLU) transformation,
            and computes the Noise Contrastive Estimation (NCE) loss logits using the projected inputs, positive targets,
            and negative samples.

            Parameters
            ----------
            proj_x : torch.Tensor
                The projected input tensor of shape (S, D), where S is the number of samples and D is the embedding dimension.
            target : torch.Tensor
                The target label indices tensor of shape (S,).
            label_embs : torch.Tensor
                The label embeddings tensor of shape (Num_labels, D).

            Returns
            -------
            torch.Tensor
                The computed NCE logits.
            """
            # compute logits for the i-th label set
            y = torch.index_select(label_embs, 0, target.long())
            negs = label_embs.unsqueeze(1).expand(-1, proj_x.size(0), -1)
            if self.target_glu:
                y = self.target_glu(y)
                negs = self.target_glu(negs)
            # proj_x: (S, D)
            # y: (S, D)
            # negs: (Neg, S, D)
            return self.compute_nce(proj_x, y, negs)

        label_embs_list = self.label_embs_concat.split(self.num_classes, 0)

        if not self.skip_masked:
            masked_indices = torch.logical_and(~padding_mask, mask_indices)
            proj_x_m = self.final_proj(x[masked_indices])
            if self.untie_final_proj:
                proj_x_m_list = proj_x_m.chunk(len(target_list), dim=-1)
            else:
                proj_x_m_list = [proj_x_m for _ in range(len(target_list))]
            logit_m_list = [
                _compute_pred(proj_x_m, t[masked_indices], label_embs_list[i])
                for i, (proj_x_m, t) in enumerate(
                    zip(proj_x_m_list, target_list)
                )
            ]
        else:
            logit_m_list = [None for _ in target_list]

        if not self.skip_nomask:
            nomask_indices = torch.logical_and(~padding_mask, ~mask_indices)
            proj_x_u = self.final_proj(x[nomask_indices])
            if self.untie_final_proj:
                proj_x_u_list = proj_x_u.chunk(len(target_list), dim=-1)
            else:
                proj_x_u_list = [proj_x_u for _ in range(len(target_list))]

            logit_u_list = [
                _compute_pred(proj_x_u, t[nomask_indices], label_embs_list[i])
                for i, (proj_x_u, t) in enumerate(
                    zip(proj_x_u_list, target_list)
                )
            ]
        else:
            logit_u_list = [None for _ in target_list]

        result = {
            "logit_m_list": logit_m_list,
            "logit_u_list": logit_u_list,
            "padding_mask": padding_mask,
            "features_pen": features_pen,
            "score_list": score_list
        }
        return result

    def extract_features(
        self,
        source: torch.Tensor,
        spk_emb: torch.Tensor = None,
        padding_mask: Optional[torch.Tensor] = None,
        mask: bool = False,
        ret_conv: bool = False,
        output_layer: Optional[int] = None,
        tap: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extracts features from the input source tensor using the model's encoder.

        Parameters
        ----------
        source : torch.Tensor
            Input tensor containing the source features, typically of shape (batch, time, features).
        spk_emb : torch.Tensor
            Speaker embedding tensor, used for conditioning the encoder.
        padding_mask : Optional[torch.Tensor], optional
            Boolean tensor indicating padded positions in the input (default is None).
        mask : bool, optional
            If True, applies masking during feature extraction (default is False).
        ret_conv : bool, optional
            If True, returns the convolutional features before the encoder; otherwise, returns encoder output (default is False).
        output_layer : Optional[int], optional
            If specified, extracts features from the given encoder layer (default is None, which uses the final layer).
        tap : bool, optional
            If True, enables tap mode in the encoder (default is False).

        Returns
        -------
        res : torch.Tensor
            The extracted features, either from the convolutional stack or the encoder, depending on `ret_conv`.
        padding_mask : torch.Tensor or None
            The updated padding mask after feature extraction, or None if not provided.
        """

        features = self.forward_features(source, padding_mask)

        if padding_mask is not None:
            # logger.info("Batch generation mode!")
            padding_mask = self.forward_padding_mask(features, padding_mask)

        features = features.transpose(1, 2)
        features = self.layer_norm(features)

        if self.post_extract_proj is not None:
            features = self.post_extract_proj(features)

        x, layer_results = self.encoder(
            features,
            spk_emb,
            padding_mask=padding_mask,
            layer=None if output_layer is None else output_layer - 1,
            tap=tap
        )
        res = features if ret_conv else x

        if tap:
            if ret_conv:
                return res, [res] + layer_results
            else:
                return res, layer_results
        else:
            return res, padding_mask

    def get_logits(self, net_output: Dict[str, torch.Tensor], is_masked: bool = True) -> List[torch.FloatTensor]:
        """
        Retrieve a list of logits from the network output based on masking.

        Parameters
        ----------
        net_output : dict
            Dictionary containing network outputs, expected to have keys
            "logit_m_list" and "logit_u_list" corresponding to masked and unmasked logits, respectively.
        is_masked : bool, optional
            If True, retrieves masked logits ("logit_m_list"); otherwise, retrieves unmasked logits ("logit_u_list").
            Default is True.

        Returns
        -------
        list of torch.Tensor
            List of logits converted to float tensors. Only non-None entries are included.
        """
        if is_masked:
            logits_list = net_output["logit_m_list"]
        else:
            logits_list = net_output["logit_u_list"]
        logits_list = [x.float() for x in logits_list if x is not None]
        return logits_list

    def get_targets(self, net_output: Dict[str, torch.Tensor], is_masked: bool = True) -> List[torch.LongTensor]:
        """
        Generates target tensors for each set of logits in the network output.

        Parameters
        ----------
        net_output : dict
            Dictionary containing network outputs, expected to have keys
            "logit_m_list" and "logit_u_list" corresponding to masked and unmasked logits, respectively.
        is_masked : bool, optional
            If True, retrieves masked logits ("logit_m_list"); otherwise, retrieves unmasked logits ("logit_u_list").
            Default is True.

        Returns
        -------
        targets_list : list of torch.Tensor
            A list of tensors, each containing zeros with shape (batch_size,),
            where batch_size corresponds to the first dimension of each logits tensor.
        """
        logits_list = self.get_logits(net_output, is_masked)
        targets_list = [
            x.new_zeros(x.size(0), dtype=torch.long) for x in logits_list
        ]
        return targets_list

    def get_extra_losses(self, net_output: Dict[str, torch.Tensor]) -> Tuple[List[torch.Tensor], List[str]]:
        """
        Extracts additional loss terms from the network output.

        Parameters
        ----------
        net_output : dict Dictionary containing network outputs, expected to have keys
            "logit_m_list" and "logit_u_list" corresponding to masked and unmasked logits, respectively.

        Returns
        -------
        extra_losses : list of torch.Tensor
            List of extra loss tensors found in the network output.
        names : list of str
            List of names corresponding to the extra losses.
        """
        extra_losses = []
        names = []

        if "features_pen" in net_output:
            extra_losses.append(net_output["features_pen"])
            names.append("features_pen")

        return extra_losses, names

    def get_logits_ctr(self, net_output: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Processes a list of logits tensors from the network output and returns a single 2D tensor.

        This method takes the "score_list" from the provided network output, transposes and reshapes each tensor,
        and concatenates them along the batch dimension if there are multiple tensors. If there is only one tensor,
        it is transposed and reshaped directly.

        Parameters
        ----------
        net_output : dict
            Dictionary containing network outputs, expected to have keys
            "logit_m_list" and "logit_u_list" corresponding to masked and unmasked logits, respectively.

        Returns
        -------
        torch.Tensor
            A 2D tensor of shape (B * T, C) if a single tensor is provided, or (N * B * T, C) if multiple tensors are concatenated,
            where N is the number of tensors in "score_list".
        """
        logits_list = net_output["score_list"]
        if len(logits_list) > 1:
            logits_B = []
            for logits in logits_list:
                logits = logits.transpose(0, 2)
                logits = logits.reshape(-1, logits.size(-1))
                logits_B.append(logits)
            logits_B = torch.cat(logits_B, dim=0)
        else:
            logits = logits_list[0]
            logits = logits.transpose(0, 2)
            logits_B = logits.reshape(-1, logits.size(-1))
        return logits_B

    def get_targets_ctr(self, net_output: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Generate a zero tensor of target labels for contrastive learning.

        Parameters
        ----------
        net_output : dict
            Dictionary containing network outputs, expected to have keys
            "logit_m_list" and "logit_u_list" corresponding to masked and unmasked logits, respectively.

        Returns
        -------
        torch.Tensor
            A 1D tensor of zeros with dtype torch.long. The length is calculated as
            logits.size(1) * logits.size(2) * len(logits_list), where logits is the first
            tensor in "score_list".
        """
        logits_list = net_output["score_list"]
        logits = logits_list[0]
        return logits.new_zeros(
            logits.size(1) * logits.size(2) * len(logits_list),
            dtype=torch.long)

    def remove_pretraining_modules(self):
        """
        Removes modules related to pretraining from the model.

        This method sets the `target_glu` and `final_proj` attributes to `None`,
        effectively removing the pretraining-specific modules from the model instance.

        Notes
        -----
        This is typically used to clean up the model after pretraining is complete,
        preparing it for downstream tasks or inference.
        """
        self.target_glu = None
        self.final_proj = None
        self.mask_emb = None
        self.label_embs_concat = None
        self.encoder.layers[12] = None
        self.encoder.layers[13] = None
        self.encoder.layers[14] = None
        self.encoder.cond_layer_norm = None
        self.layer_proj = None


if __name__ == "__main__":
    # Define a sample configuration
    torch.manual_seed(42)
    import yaml
    cfg = ContentvecConfig(
        label_rate=50,
        encoder_layers=12,
        encoder_layers_1=3,
        encoder_embed_dim=768,
        encoder_ffn_embed_dim=3072,
        encoder_attention_heads=8,
        num_negatives=10,
        cross_sample_negatives=5,
        mask_prob=0.5,
        mask_length=10,
    )

    with open("/home/higashi/git_projects/DPSContentVec/dpscontentvec/contentvec.yaml", "r") as f:
        config = yaml.safe_load(f)
    # Prepare data module configuration
    task_cfg = ContentvecPretrainingConfig(
        data=config["task"]["data"],
        fine_tuning=False,
        labels=config["task"]["labels"],
        label_dir=config["task"]["label_dir"],
        label_rate=config["model"]["label_rate"],
        max_tokens=config["task"]["max_tokens"],
        sample_rate=config["task"]["sample_rate"],
        normalize=config["task"]["normalize"],
        max_keep_size=config["task"]["max_sample_size"],
        min_sample_size=config["task"]["min_sample_size"],
        max_sample_size=config["task"]["max_sample_size"],
        random_crop=config["task"]["random_crop"],
        crop=config["task"]["crop"],
        pad_audio=config["task"]["pad_audio"],
        spk2info=config["task"]["spk2info"],
        num_workers=2,
    )
    # Load dictionaries
    dictionaries = [Dictionary.load(
        f"{task_cfg.label_dir}/dict.{label}.txt") for label in task_cfg.labels]

    # Initialize the model
    model = ContentvecModel(cfg, task_cfg, dictionaries)
    print(model)

    # Dummy input for testing
    batch_size = 2  # Single audio file
    seq_len = 16000  # Assuming 1 second of audio at a 16kHz sample rate
    emb_dim = 256  # Embedding dimension
    source = torch.randn(batch_size, seq_len)  # Shape [1, seq_len]
    source_1 = torch.randn(batch_size, seq_len)  # Input waveform batch 1
    source_2 = torch.randn(batch_size, seq_len)  # Input waveform batch 2
    spk_emb = torch.randn(batch_size, emb_dim)  # Speaker embedding
    padding_mask = torch.zeros(
        batch_size, seq_len, dtype=torch.bool)  # No padding
    target_list = [torch.randint(0, 2, (batch_size, seq_len // 4))]
    net_input = {"source_1": source_1, "source_2": source_2,
                 "spk_emb": spk_emb, "padding_mask_1": padding_mask}

    # Call the extract_features method
    features, _ = model.extract_features(
        source=source,
        spk_emb=None,
        padding_mask=None,
        mask=False,
        ret_conv=False,
        output_layer=12,
        tap=False
    )

    # Assertions to validate the output
    assert features is not None, "Features should not be None"
    assert features.shape[0] == batch_size, "Features batch size mismatch"
    # assert features.shape[2] == emb_dim, "Features embedding dimension mismatch"
    print(features)
    print(features.size())
    print("Test passed: extract_features method works as expected.")

    output = model.forward(
        **net_input,
        target_list=target_list,
    )
    print(output.keys())
    print(len(output["logit_m_list"]))
    print(output["logit_m_list"][0].size())
    print(output["logit_u_list"][0].size())
    print(output["features_pen"])
    print(model.get_targets(output, False))
