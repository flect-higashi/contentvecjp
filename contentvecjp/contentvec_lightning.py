"""
PyTorch Lightning module for ContentVec model training and validation.

Part of code adopted from https://github.com/pytorch/audio/blob/main/examples/hubert/lightning_modules.py,
licensed under the BSD2-Clause license found in the
https://github.com/pytorch/audio/blob/main/LICENSE
Copyright (c) 2017 Facebook Inc. (Soumith Chintala),
All rights reserved.

Modified by Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
import torch
from torch.utils.data import DataLoader
import lightning as L
from contentvecjp.models import ContentvecModel
from contentvecjp.configs import (
    ContentvecCriterionConfig,
    ContentvecPretrainingConfig,
    ContentvecOptimizerConfig,
    ContentvecConfig,
)
from contentvecjp.utils import (
    LabelEncoder,
    Dictionary,
    contentvec_loss,
    weighted_ctr_loss,
)
from contentvecjp.data import (
    ContentvecDataset,
    BatchBySizeSampler,
    DistributedBatchBySizeSampler,
    StatefulDataLoader,
)
from dataclasses import asdict
import os


class ContentvecLightningModule(L.LightningModule):
    """
    PyTorch Lightning wrapper for ContentVec model training and validation.

    This module implements the training loop, loss computation, and
    optimization strategy for ContentVec pretraining. It supports
    gradient accumulation, automatic mixed precision training, and
    distributed training with DDP.

    Parameters
    ----------
    model : ContentvecModel
        The ContentVec model class (not instantiated).
    cfg : ContentvecConfig
        Model configuration.
    task_cfg : ContentvecPretrainingConfig
        Pretraining task configuration.
    criterion_cfg : ContentvecCriterionConfig
        Loss function configuration.
    optimizer_cfg : ContentvecOptimizerConfig
        Optimizer and learning rate scheduler configuration.

    Attributes
    ----------
    model : ContentvecModel
        Instantiated ContentVec model.
    cfg : ContentvecConfig
        Model configuration.
    criterion_cfg : ContentvecCriterionConfig
        Loss function configuration.
    task_cfg : ContentvecPretrainingConfig
        Pretraining task configuration.
    optimizer_cfg : ContentvecOptimizerConfig
        Optimizer configuration.
    loss_weights : List[float]
        Weights for different loss components.
    pred_masked_weight : float
        Weight for masked prediction loss.
    pred_nomask_weight : float
        Weight for unmasked prediction loss.
    log_keys : List[str]
        Keys to log during training.
    mask_stats : Dict
        Statistics for masked frame accuracy.
    unmask_stats : Dict
        Statistics for unmasked frame accuracy.
    update_freq : int
        Gradient accumulation steps.
    loss_scaler : torch.amp.GradScaler
        Gradient scaler for mixed precision training.
    target_dictionary : Dictionary, optional
        Target dictionary for fine-tuning.
    dictionaries : List[Dictionary], optional
        List of dictionaries for pretraining.
    """

    def __init__(
        self,
        model: ContentvecModel,
        cfg: ContentvecConfig,
        task_cfg: ContentvecPretrainingConfig,
        criterion_cfg: ContentvecCriterionConfig,
        optimizer_cfg: ContentvecOptimizerConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters({
            "cfg": asdict(cfg),
            "task_cfg": asdict(task_cfg),
            "criterion_cfg": asdict(criterion_cfg),
            "optimizer_cfg": asdict(optimizer_cfg),
        })
        self.cfg = cfg
        self.criterion_cfg = criterion_cfg
        self.task_cfg = task_cfg
        self.optimizer_cfg = optimizer_cfg
        self.automatic_optimization = False
        self.loss_weights = criterion_cfg.loss_weights
        self.pred_masked_weight = criterion_cfg.pred_masked_weight
        self.pred_nomask_weight = criterion_cfg.pred_nomask_weight
        self.log_keys = criterion_cfg.log_keys

        self.loss = contentvec_loss
        self.crt_loss = weighted_ctr_loss
        self.mask_stats = self._reset_stats()
        self.unmask_stats = self._reset_stats()
        self.update_freq = self.optimizer_cfg.update_freq
        self.loss_scaler = torch.amp.GradScaler(init_scale=2**10)

        # Load dictionaries
        if self.task_cfg.fine_tuning:
            self.target_dictionary = self.load_dictionaries()
            self.model = model(cfg, task_cfg, self.target_dictionary)
        else:
            self.dictionaries = self.load_dictionaries()
            self.model = model(cfg, task_cfg, self.dictionaries)

    def _step(self, batch, batch_idx, step_type: str):
        """
        Perform a single training or validation step.

        Computes forward pass, loss, and accuracy metrics for a batch.

        Parameters
        ----------
        batch : Dict
            Batch of data
        batch_idx : int
            Index of the current batch.
        step_type : str
            Type of step, either 'train' or 'val'.

        Returns
        -------
        loss : torch.Tensor or None
            Computed loss value. None if batch is invalid or loss is
            NaN/Inf.
        batch_size : int or None
            Number of samples in the batch. None if batch is invalid.

        Notes
        -----
        This method computes both the main prediction loss and the
        contrastive loss. Accuracy statistics are updated for both
        masked and unmasked predictions.
        """
        if batch is None:
            return None, None

        if step_type == "val":
            with torch.no_grad():
                net_output = self.model(
                    target_list=batch["target_list"],
                    **batch["net_input"],
                )
        else:
            net_output = self.model(
                target_list=batch["target_list"],
                **batch["net_input"],
            )

        # Only log to progress bar at specific intervals
        logit_m = net_output["logit_m_list"][0]
        logit_u = net_output["logit_u_list"][0]
        feature_penalty = net_output["features_pen"]
        loss = self.loss(
            logit_m=logit_m,
            logit_u=logit_u,
            feature_penalty=feature_penalty,
            masked_weight=self.pred_masked_weight,
            unmasked_weight=self.pred_nomask_weight,
            feature_weight=self.loss_weights[0],
            reduction="sum"
        )
        # Compute contrastive loss
        logits_ctr = self.model.get_logits_ctr(net_output).float()[0]
        target_ctr = self.model.get_targets_ctr(net_output)[0]
        p = self.crt_loss(
            logits_ctr=logits_ctr,
            target_ctr=target_ctr,
            loss_weight=self.loss_weights[1] *
            self.global_step,
            reduction="sum"
        )
        loss += p

        batch_size = logit_m.size(0)
        if not torch.isinf(loss) and not torch.isnan(loss):
            self.log(
                f"{step_type}_loss",
                loss.item() / logit_m.size(0),
                on_step=step_type == "train",
                on_epoch=True,
                batch_size=batch_size,
                sync_dist=True,
                prog_bar=True
            )

        correct_m, count_m = self._compute_accuracy(logit_m)
        correct_u, count_u = self._compute_accuracy(logit_u)
        self.mask_stats[step_type]["correct"] += correct_m
        self.mask_stats[step_type]["count"] += count_m
        self.unmask_stats[step_type]["correct"] += correct_u
        self.unmask_stats[step_type]["count"] += count_u

        self.log(
            f"{step_type}_masked_accuracy",
            self.mask_stats[step_type]["correct"] /
            self.mask_stats[step_type]["count"],
            on_step=step_type == "train",
            on_epoch=True,
            sync_dist=True,
            prog_bar=step_type == "train",
            batch_size=batch_size,
        )
        self.log(
            f"{step_type}_unmasked_accuracy",
            self.unmask_stats[step_type]["correct"] /
            self.unmask_stats[step_type]["count"],
            on_step=step_type == "train",
            on_epoch=True,
            sync_dist=True,
            prog_bar=step_type == "train",
            batch_size=batch_size,
        )
        return loss, batch_size

    def training_step(self, batch, batch_idx):
        """
        Execute a single training step with gradient accumulation and AMP.

        This method implements a custom training loop that accounts for
        variable-length sequences in distributed training. Loss is scaled
        by the number of frames to ensure proper gradient averaging across
        GPUs.

        Parameters
        ----------
        batch : Dict
            Batch of training data.
        batch_idx : int
            Index of the current batch.

        Returns
        -------
        None
            Always returns None as optimization is handled manually.

        Notes
        -----
        Training procedure:
        1. For each GPU, compute loss scaled by (N / num_frames), where
           N is world size and num_frames is the sum of masked frames
           across all GPUs.
        2. Sync and average gradients across all GPUs. Final gradient
           is (sum of gradients) / num_frames.
        3. Update parameters on each GPU.

        This approach accounts for variability in the number of masked
        frames in variable-length sequential data. Gradient accumulation
        is performed every update_freq steps.

        The optimizer and scheduler are updated manually to accommodate
        the gradient accumulation strategy. Mixed precision training is
        enabled using torch.amp.autocast.
        """
        final_microbatch = (batch_idx + 1) % self.update_freq == 0 or (
            batch_idx + 1) == len(self.trainer.train_dataloader)

        opt = self.optimizers()
        with torch.amp.autocast(
            device_type="cuda",
            enabled=True,
            dtype=torch.float16
        ):
            loss, num_frame = self._step(batch, batch_idx, "train")
        if torch.isinf(loss) or torch.isnan(loss):
            opt.zero_grad(set_to_none=True)
            return None
        if self.trainer.world_size > 1:
            num_frames = self.all_gather(num_frame)
            loss *= num_frames.size(0) / num_frames.sum()

        # Scale the loss for gradient accumulation
        with self.trainer.strategy.block_backward_sync():
            if not final_microbatch:
                loss /= self.update_freq
                loss = self.loss_scaler.scale(loss)
                self.manual_backward(loss)

            else:
                loss /= self.update_freq
                loss = self.loss_scaler.scale(loss)
                self.manual_backward(loss)
                self.log(
                    "loss_scale", self.loss_scaler.get_scale(),
                    prog_bar=False, on_step=True
                )
                self.loss_scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.optimizer_cfg.clip_norm
                )
                self.loss_scaler.step(opt)
                sch = self.lr_schedulers()
                sch.step()
                self.loss_scaler.update()
                opt.zero_grad(set_to_none=True)
                lr = opt.param_groups[0]["lr"]
                self.log("lr", lr, on_step=True, prog_bar=False)
        return None

    def validation_step(self, batch, batch_idx):
        """
        Execute a single validation step.

        Parameters
        ----------
        batch : Dict
            Batch of validation data.
        batch_idx : int
            Index of the current batch.

        Returns
        -------
        torch.Tensor or None
            Validation loss for the batch. None if batch is invalid.
        """
        return self._step(batch, batch_idx, "val")[0]

    def on_validation_end(self):
        """
        Reset validation statistics at the end of validation epoch.

        This method resets the accuracy statistics for both masked and
        unmasked predictions to prepare for the next validation epoch.
        """
        self.mask_stats["val"]["correct"] = 0.0
        self.mask_stats["val"]["count"] = 0.0
        self.unmask_stats["val"]["correct"] = 0.0
        self.unmask_stats["val"]["count"] = 0.0

    def configure_optimizers(self):
        """
        Configure optimizer and learning rate scheduler.

        Refer to fairseq's FairseqOptimizer for more details.
        # class FairseqAdam(FairseqOptimizer):
        #     Adam optimizer for fairseq.
        #     Important note: this optimizer corresponds to the "AdamW" variant of
        #     Adam in its weight decay behavior. As such, it is most closely
        #     analogous to torch.optim.AdamW from PyTorch.

        Returns
        -------
        Dict
            Optimizer and scheduler configuration.
        """
        base_optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.optimizer_cfg.lr[0],
            betas=self.optimizer_cfg.adam_betas,
            eps=self.optimizer_cfg.adam_eps,
            weight_decay=self.optimizer_cfg.weight_decay,
            foreach=True,
        )

        # Define the learning rate scheduler
        def lr_lambda(current_step):
            # Calculate the effective step based on update_freq
            effective_step = current_step * self.update_freq

            # Warmup phase
            if effective_step < self.optimizer_cfg.warmup_updates:
                return float(effective_step) / float(
                    max(1, self.optimizer_cfg.warmup_updates)
                )
            # Decay phase
            else:
                return max(
                    0.0,
                    (
                        (self.optimizer_cfg.max_update - effective_step)
                        / float(
                            max(
                                1,
                                self.optimizer_cfg.max_update -
                                self.optimizer_cfg.warmup_updates
                            )
                        )
                    ),
                )

        # Attach the scheduler to the optimizer
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            base_optimizer, lr_lambda=lr_lambda
        )

        # Return both the optimizer and the scheduler
        return {
            "optimizer": base_optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
            },
        }

    def load_dictionaries(self):
        """
        Load label dictionaries for the task.

        Returns
        -------
        Dictionary or List[Dictionary]
            Single dictionary if fine-tuning is enabled, otherwise a
            list of dictionaries for each label type.

        Notes
        -----
        Dictionaries are loaded from the label directory specified in
        task configuration. The dictionary files are expected to be
        named 'dict.{label}.txt'.
        """
        label_dir = (
            self.task_cfg.data if self.task_cfg.label_dir is None
            else self.task_cfg.label_dir
        )
        dictionaries = [
            Dictionary.load(f"{label_dir}/dict.{label}.txt")
            for label in self.task_cfg.labels
        ]
        return dictionaries[0] if self.task_cfg.fine_tuning else dictionaries

    def get_label_dir(self) -> str:
        """
        Get the directory containing label files.

        Returns
        -------
        str
            Path to the label directory.

        Notes
        -----
        Falls back to task data directory if label_dir is not specified.
        """
        return (
            self.task_cfg.label_dir if self.task_cfg.label_dir
            else self.task_cfg.data
        )

    def _create_dataset(self, split: str) -> ContentvecDataset:
        """
        Create a ContentVec dataset for the specified split.

        Parameters
        ----------
        split : str
            Dataset split name, either 'train' or 'valid'.

        Returns
        -------
        ContentvecDataset
            Instantiated dataset for the specified split.

        Notes
        -----
        The dataset is configured with label processors, dictionaries,
        and various preprocessing options from the task configuration.
        Label files are expected to be named '{split}.{label}'.
        """
        manifest = f"{self.task_cfg.data}/{split}.tsv"
        dicts = (
            [self.target_dictionary] if self.task_cfg.fine_tuning
            else self.dictionaries
        )
        self.pad_list = [dict.pad() for dict in dicts]
        eos_list = [dict.eos() for dict in dicts]
        procs = [LabelEncoder(dict) for dict in dicts]
        paths = [
            f"{self.get_label_dir()}/{split}.{label}"
            for label in self.task_cfg.labels
        ]

        return ContentvecDataset(
            manifest,
            sample_rate=self.task_cfg.sample_rate,
            label_paths=paths,
            label_rates=self.task_cfg.label_rate,
            pad_list=self.pad_list,
            eos_list=eos_list,
            label_processors=procs,
            max_keep_sample_size=self.task_cfg.max_keep_size,
            min_keep_sample_size=self.task_cfg.min_sample_size,
            max_sample_size=self.task_cfg.max_sample_size,
            pad_audio=self.task_cfg.pad_audio,
            normalize=self.task_cfg.normalize,
            store_labels=False,
            random_crop=self.task_cfg.random_crop,
            crop=self.task_cfg.crop,
            single_target=self.task_cfg.single_target,
            spk2info=self.task_cfg.spk2info,
        )

    def train_dataloader(self) -> StatefulDataLoader:
        """
        Create the training DataLoader with distributed sampling.

        Returns
        -------
        StatefulDataLoader
            DataLoader configured for training with batch-by-size
            sampling and distributed training support.

        Notes
        -----
        The DataLoader uses:
        - Batch-by-size sampling for efficient batching of
          variable-length sequences
        - Distributed sampling for multi-GPU training
        - Epoch-based shuffling with deterministic seeding
        - Stateful checkpointing for resumable training

        Batch size is determined dynamically based on max_tokens
        constraint and sequence lengths.
        """
        train_dataset = self._create_dataset("train")
        collate_fn = train_dataset.collater
        batch_sampler = BatchBySizeSampler(
            train_dataset,
            num_tokens_fn=train_dataset.num_tokens,
            max_tokens=self.task_cfg.max_tokens,
            max_sentences=None,
            required_batch_size_multiple=8,
            shuffle=True,
            seed=self.trainer.current_epoch,
            ignore_invalid_inputs=True,
        )
        batch_sampler = DistributedBatchBySizeSampler(
            batch_sampler,
            num_replicas=self.trainer.world_size,
            rank=self.trainer.global_rank,
            shuffle=True,
            drop_last=False,
        )
        batch_sampler.set_epoch(self.trainer.current_epoch)

        return StatefulDataLoader(
            train_dataset,
            batch_sampler=batch_sampler,
            num_workers=self.task_cfg.num_workers,
            collate_fn=collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        """
        Create the validation DataLoader.

        Returns
        -------
        DataLoader
            DataLoader configured for validation with batch-by-size
            sampling.

        Notes
        -----
        The validation DataLoader uses:
        - Batch-by-size sampling without shuffling
        - Half the number of workers compared to training
        - No distributed sampling (handled by Lightning)
        - Standard DataLoader (not StatefulDataLoader)

        Validation batches are created deterministically to ensure
        consistent validation metrics across epochs.
        """
        val_dataset = self._create_dataset("valid")
        collate_fn = val_dataset.collater
        batch_sampler = BatchBySizeSampler(
            val_dataset,
            num_tokens_fn=val_dataset.num_tokens,
            max_tokens=self.task_cfg.max_tokens,
            max_sentences=None,
            required_batch_size_multiple=1,
            shuffle=False,
            ignore_invalid_inputs=True,
        )
        return DataLoader(
            val_dataset,
            batch_sampler=batch_sampler,
            num_workers=self.task_cfg.num_workers // 2,
            collate_fn=collate_fn,
        )

    @staticmethod
    def _compute_accuracy(logits: torch.Tensor):
        """
        Compute accuracy from logits.

        Accuracy is defined as the proportion of samples where the
        positive class (index 0) has both the maximum and minimum
        values in the logits.

        Parameters
        ----------
        logits : torch.Tensor
            Logits tensor of shape (batch_size, num_classes).

        Returns
        -------
        correct : int
            Number of correct predictions.
        count : int
            Total number of predictions.

        Notes
        -----
        This accuracy metric is specific to contrastive learning where
        the target is always at index 0. Samples where both argmax and
        argmin equal 0 are excluded from the correct count.
        """
        with torch.no_grad():
            max = logits.argmax(-1) == 0
            min = logits.argmin(-1) == 0
            both = max & min
            corr = max.long().sum().item() - both.long().sum().item()
            count = max.numel()
        return corr, count

    @staticmethod
    def _reset_stats():
        """
        Create a fresh statistics dictionary.

        Returns
        -------
        Dict
            Dictionary with nested structure for tracking correct
            predictions and total counts for both train and validation.

        Notes
        -----
        Statistics are reset at the beginning of training and at the
        end of each validation epoch.
        """
        return {
            "train": {
                "correct": 0.0,
                "count": 0.0,
            },
            "val": {
                "correct": 0.0,
                "count": 0.0,
            },
        }

    def on_train_end(self):
        """
        Save the final model checkpoint at the end of training.

        This method removes pretraining-specific modules and saves the
        final model state along with configuration to the checkpoint
        directory.

        Notes
        -----
        The checkpoint is saved to the directory specified by the
        ModelCheckpoint callback. If no callback is found, defaults
        to './checkpoints'.

        The saved checkpoint contains:
        - 'state_dict': Model parameters without pretraining modules
        - 'config': Model configuration with remove_pretraining_modules
          flag set to True

        The checkpoint filename is 'contentvec_jp.pt'.
        """
        self.model.remove_pretraining_modules()
        checkpoint_callback = self.trainer.checkpoint_callback
        ckpt_dir = (
            checkpoint_callback.dirpath if checkpoint_callback
            else "./checkpoints"
        )
        config = asdict(self.cfg)
        config["remove_unused_paramerters"] = True
        ckpt = {
            "state_dict": self.model.state_dict(),
            "config": config,
        }
        ckpt_name = "contentvec_jp.pt"
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save(ckpt, f"{ckpt_dir}/{ckpt_name}")
