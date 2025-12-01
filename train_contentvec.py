"""
Train ContentVec model with specified configuration.

Copyright (c) 2025 Sho Higashi.
This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""
import yaml
import logging
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger

from contentvecjp.configs import (
    ContentvecConfig,
    ContentvecOptimizerConfig,
    ContentvecPretrainingConfig,
    ContentvecCriterionConfig,
)
from contentvecjp.contentvec_lightning import ContentvecLightningModule
from contentvecjp.utils import CustomTQDMProgressBar
from contentvecjp.models.contentvec import ContentvecModel
import argparse
import pathlib
from copy import deepcopy


class ScaledTensorBoardLogger(TensorBoardLogger):
    def __init__(self, step_scale_factor=1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_scale_factor = step_scale_factor

    def log_metrics(self, metrics, step):
        # Scale the step by the factor
        scaled_step = step // self.step_scale_factor if step is not None else step
        super().log_metrics(metrics, scaled_step)


def _parse_scalar(value: str):
    try:
        return yaml.safe_load(value)
    except yaml.YAMLError:
        raise ValueError(f"Cannot parse the override value: {value}")


def _set_by_dotted_path(d: dict, dotted_key: str, value):
    keys = dotted_key.split(".")
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def apply_overrides(config: dict, overrides: dict) -> dict:
    """
    Apply overrides like {'task.max_tokens': 800000, 'optimization.lr': [0.0003]}
    to a deep copy of `config` and return it.
    """
    out = deepcopy(config)
    for k, v in overrides.items():
        _set_by_dotted_path(out, k, _parse_scalar(v))
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Train ContentVec model with specified configuration"
    )
    parser.add_argument(
        "-i", "--input_yaml",
        type=pathlib.Path,
        required=True,
        help="Path to the input YAML configuration file"
    )
    parser.add_argument(
        "--override_config",
        type=str,
        nargs='*',
        default=[],
        help="List of configuration overrides in the format key=value"
    )
    parser.add_argument(
        "--restore_ckpt_path",
        type=pathlib.Path,
        default=None,
        help="Path to the checkpoint file to restore from"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable fast_dev_run mode for debugging"
    )

    args = parser.parse_args()

    args.override_config = dict(item.split("=", 1)
                                for item in args.override_config)
    # Load configuration from contentvec.yaml
    with open(args.input_yaml, "r") as f:
        config = yaml.safe_load(f)
    config = apply_overrides(config, args.override_config)

    logging.basicConfig(level=logging.INFO)
    seed_everything(config["common"]["seed"], workers=True)

    task_cfg = ContentvecPretrainingConfig(**config["task"])
    model_cfg = ContentvecConfig(**config["model"])
    criterion_cfg = ContentvecCriterionConfig(**config["criterion"])
    optimizer_cfg = ContentvecOptimizerConfig(**config["optimization"])

    validate_interval_updates = config["common"]["validate_interval_updates"]
    log_interval_updates = config["common"]["log_interval"]
    trainer_max_steps = config["optimization"]["max_update"]
    update_freq = config["optimization"]["update_freq"]

    if update_freq > 1:
        optimizer_cfg.max_update *= update_freq
        optimizer_cfg.warmup_updates *= update_freq
        validate_interval_updates *= update_freq
        log_interval_updates *= update_freq

    # Initialize model
    model = ContentvecLightningModule(
        ContentvecModel,
        model_cfg,
        task_cfg,
        criterion_cfg,
        optimizer_cfg,
    )

    # Set up callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
        filename="checkpoint_best",
        save_weights_only=False,
        verbose=True,
    )

    train_checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        save_top_k=-1,
        save_on_train_epoch_end=True,
        filename="checkpoint_{epoch:03d}",
        save_weights_only=False,
        verbose=True,
    )

    tqdm_progress_bar = CustomTQDMProgressBar(update_freq=update_freq)

    logger = ScaledTensorBoardLogger(
        step_scale_factor=update_freq,  # or any other factor you want
        save_dir=config["common"]["tensorboard_logdir"],
        name="contentvec"
    )

    # Initialize trainer
    trainer = Trainer(
        max_steps=trainer_max_steps,
        accelerator="gpu",
        strategy="ddp_find_unused_parameters_true",
        use_distributed_sampler=False,
        devices="auto",
        callbacks=[
            checkpoint_callback,
            train_checkpoint_callback,
            tqdm_progress_bar,
        ],
        logger=logger,
        enable_model_summary=True,
        enable_checkpointing=True,
        enable_progress_bar=False,
        val_check_interval=validate_interval_updates,
        check_val_every_n_epoch=None,
        reload_dataloaders_every_n_epochs=1,
        log_every_n_steps=log_interval_updates,
        fast_dev_run=True if args.debug else False,
    )

    # Train the model
    trainer.fit(
        model,
        ckpt_path=args.restore_ckpt_path
    )


if __name__ == "__main__":
    # sample usage:
    # python train_contentvec.py -i contentvecjp/input/contentvec.yaml
    # --override_config task.data=contentvecjp/input/input_100/metadata \
    # task.label_dir=contentvecjp/input/input_100/label \
    # task.spk2info=contentvecjp/input/input_100/metadata/spk2info.dict
    main()
