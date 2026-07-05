#!/usr/bin/env python
"""Train a DarkSirenNetwork against a filled ZarrStore.

Each invocation gets its own auto-numbered checkpoints/<analysis_mode>_<N>/ and
csv_logs/<analysis_mode>_<N>/ slot, so retraining the same store with different
settings (lr, n_layers, ...) never overwrites a previous checkpoint -- N is picked
as one past the highest existing slot for that run + analysis_mode.

Usage:
    python scripts/train.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import swyft
from pytorch_lightning.loggers import CSVLogger

from dark_siren_sbi import paths
from dark_siren_sbi.config import load_config, resolve_accelerator, save_config
from dark_siren_sbi.networks import build_network


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--max-epochs", type=int, default=None, help="Override training.max_epochs")
    parser.add_argument("--slot", type=str, default=None, help="Force a specific slot name (e.g. ntot_shape_3) instead of auto-incrementing")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.max_epochs is not None:
        config.training.max_epochs = args.max_epochs

    store = swyft.ZarrStore(
        str(paths.store_path(config.run_name)), sync_path=str(paths.store_sync_path(config.run_name))
    ).get_sample_store()

    network = build_network(config)
    datamodule = swyft.SwyftDataModule(
        store,
        val_fraction=config.training.val_fraction,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
    )

    run_dir = paths.run_dir(config.run_name)
    slot = args.slot or paths.next_checkpoint_slot(config.run_name, config.network.analysis_mode)
    csv_logger = CSVLogger(str(run_dir), name="csv_logs", version=slot)
    # CSVLogger with a string version doesn't pre-create its log_dir; PL's save_hparams_to_yaml
    # checks for the directory before the first log() call creates it via experiment.__init__.
    Path(csv_logger.log_dir).mkdir(parents=True, exist_ok=True)
    trainer = swyft.SwyftTrainer(
        accelerator=resolve_accelerator(config.training),
        devices=1,
        max_epochs=config.training.max_epochs,
        logger=csv_logger,
        default_root_dir=str(run_dir),
    )
    trainer.fit(network, datamodule)

    # swyft.AdamWReduceLROnPlateau.configure_callbacks() always supplies its own ModelCheckpoint
    # (monitor="val_loss", no dirpath), which PyTorch Lightning's callback connector prioritizes
    # over anything passed to SwyftTrainer(callbacks=...) -- so the checkpoint lands wherever
    # Lightning resolves it (nested under the csv_logger's own name/version), not directly under
    # checkpoints/<slot>/. Copy it there explicitly for a layout matching the curated
    # outputs/nbin200_example_run/ example.
    best_path = trainer.checkpoint_callback.best_model_path
    checkpoint_dir = paths.checkpoint_dir(config.run_name, slot)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, checkpoint_dir / Path(best_path).name)
    save_config(config, checkpoint_dir / "config.yaml")

    print(f"Best checkpoint copied to {checkpoint_dir / Path(best_path).name}")


if __name__ == "__main__":
    main()
