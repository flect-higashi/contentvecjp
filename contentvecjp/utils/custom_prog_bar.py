"""
Custom TQDM Progress Bar for PyTorch Lightning.

Copyright (c) Sho Higashi.
Licensed under the MIT License found in the LICENSE file in the project root.
"""
from lightning.pytorch.callbacks import Callback
from tqdm import tqdm


class CustomTQDMProgressBar(Callback):
    def __init__(self, update_freq=1):
        self.train_pbar = None
        self.val_pbar = None
        self.update_freq = update_freq

    def on_train_epoch_start(self, trainer, pl_module):
        self.total_train_batches = len(
            trainer.train_dataloader) // self.update_freq
        # Close existing progress bar if it exists
        if self.train_pbar is not None:
            self.train_pbar.close()

        self.train_pbar = tqdm(
            total=self.total_train_batches,
            desc=f"Epoch {trainer.current_epoch}",
            dynamic_ncols=True,
            leave=False,
            mininterval=0.1,  # Changed from float("inf")
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        # Recreate progress bar if it was closed (e.g., after validation)
        if self.train_pbar is None or not hasattr(self.train_pbar, 'n'):
            self.total_train_batches = len(
                trainer.train_dataloader) // self.update_freq
            self.train_pbar = tqdm(
                total=self.total_train_batches,
                desc=f"Epoch {trainer.current_epoch}",
                dynamic_ncols=True,
                leave=False,
                mininterval=0.1,
            )

        metrics = trainer._logger_connector.callback_metrics
        loss = metrics.get("train_loss_step", None)
        masked_accuracy = metrics.get("train_masked_accuracy_step")
        unmasked_accuracy = metrics.get("train_unmasked_accuracy_step")

        if (batch_idx + 1) % self.update_freq == 0 or (batch_idx + 1) == len(trainer.train_dataloader):
            self.train_pbar.update(1)
            if loss is not None:
                self.train_pbar.set_postfix(
                    {
                        "v_num": f"{trainer.logger.version}",
                        "train_loss": f"{loss.item():.4f}",
                        "train_masked_accuracy": f"{masked_accuracy.item():.4f}",
                        "train_unmasked_accuracy": f"{unmasked_accuracy.item():.4f}",
                    }
                )

            self.train_pbar.set_description(
                f"Epoch {trainer.current_epoch}, Current step {trainer.global_step}")

    def on_train_epoch_end(self, trainer, pl_module):
        if self.train_pbar is not None:
            self.train_pbar.close()
            self.train_pbar = None

    def on_validation_epoch_start(self, trainer, pl_module):
        # Close train progress bar before validation
        if self.train_pbar is not None:
            self.train_pbar.close()
            self.train_pbar = None

        self.total_val_batches = len(
            trainer.val_dataloaders) // self.update_freq
        self.val_pbar = tqdm(
            total=self.total_val_batches,
            desc=f"Validation",
            dynamic_ncols=True,
            leave=True,
            mininterval=0.1,  # Changed from float("inf")
        )

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if (batch_idx + 1) % self.update_freq == 0 or (batch_idx + 1) == len(trainer.val_dataloaders):
            self.val_pbar.update(1)
            self.val_pbar.set_description(
                f"Running validation...")

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.val_pbar is not None:
            self.val_pbar.close()
            self.val_pbar = None

        # Recreate training progress bar after validation
        # Only if we're still in the middle of training
        if trainer.training:
            self.total_train_batches = len(
                trainer.train_dataloader) // self.update_freq
            self.train_pbar = tqdm(
                total=self.total_train_batches,
                desc=f"Epoch {trainer.current_epoch}",
                dynamic_ncols=True,
                leave=False,
                mininterval=0.1,
            )
