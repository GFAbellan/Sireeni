#!/usr/bin/env python
"""Optuna hyperparameter search for DarkSirenNetwork against an existing filled ZarrStore.

Searches lr, weight_decay, num_feat_param, n_layers, first_hidden_dim, width_ratio while
hard-enforcing feature_mode="split", analysis_mode="ntot_shape", train_on="soft". All
other settings (store, training.*) are taken unchanged from --config.

Only the single best trial's checkpoint is kept; per-trial scratch artifacts are deleted
as soon as each trial finishes. Resumable: rerunning with the same --output-dir continues
the same Optuna study via its sqlite storage.

Usage:
    python scripts_test/hparam_search.py --config configs/nbin200_100k_cosmo_astro.yaml --n-trials 30
"""
from __future__ import annotations

import argparse
import copy
import shutil
from pathlib import Path

import optuna
import swyft
import torch
from pytorch_lightning.callbacks import Callback

from dark_siren_sbi import paths
from dark_siren_sbi.config import load_config, resolve_accelerator, save_config
from dark_siren_sbi.networks import build_network


class PruningCallback(Callback):
    """Minimal stand-in for optuna_integration's PyTorchLightningPruningCallback.

    That callback subclasses lightning.pytorch.callbacks.Callback (the newer, separately
    installed "lightning" package), which is incompatible with this project's pinned
    pytorch_lightning==1.9.5 Trainer (PL's callback validation raises "Expected a parent").
    Subclassing pytorch_lightning.callbacks.Callback directly avoids the mismatch.
    """

    def __init__(self, trial: optuna.trial.Trial, monitor: str):
        self._trial = trial
        self._monitor = monitor

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        current_score = trainer.callback_metrics.get(self._monitor)
        if current_score is None:
            return
        self._trial.report(current_score.item(), step=trainer.current_epoch)
        if self._trial.should_prune():
            raise optuna.TrialPruned(f"Trial was pruned at epoch {trainer.current_epoch}.")


def suggest_config(trial: optuna.trial.Trial, base_config):
    config = copy.deepcopy(base_config)
    net = config.network
    net.lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    net.weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-3, log=True)
    net.num_feat_param = trial.suggest_int("num_feat_param", 1, 8)
    net.n_layers = trial.suggest_int("n_layers", 2, 5)
    net.first_hidden_dim = trial.suggest_int("first_hidden_dim", 64, 512, step=32)
    net.width_ratio = trial.suggest_float("width_ratio", 0.5, 0.95)
    # Hard-enforced, not searched.
    net.feature_mode = "split"
    net.analysis_mode = "ntot_shape"
    net.train_on = "soft"
    return config


def run_trial(trial, base_config, store, output_dir, max_epochs):
    config = suggest_config(trial, base_config)
    network = build_network(config)

    torch.manual_seed(config.seed)
    datamodule = swyft.SwyftDataModule(
        store,
        val_fraction=config.training.val_fraction,
        batch_size=config.training.batch_size,
        num_workers=config.training.num_workers,
    )

    trial_dir = output_dir / f"trial_{trial.number}"
    pruning_callback = PruningCallback(trial, monitor="val_loss")
    trainer = swyft.SwyftTrainer(
        accelerator=resolve_accelerator(config.training),
        devices=1,
        max_epochs=max_epochs,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=str(trial_dir),
        callbacks=[pruning_callback],
    )
    try:
        trainer.fit(network, datamodule)
        val_loss = trainer.checkpoint_callback.best_model_score.item()

        try:
            current_best = trial.study.best_value
        except ValueError:
            current_best = float("inf")
        if val_loss < current_best:
            best_ckpt_path = output_dir / "best_checkpoint.ckpt"
            shutil.copy2(trainer.checkpoint_callback.best_model_path, best_ckpt_path)
            save_config(config, output_dir / "best_checkpoint_config.yaml")

        return val_loss
    finally:
        shutil.rmtree(trial_dir, ignore_errors=True)
        del network, trainer, datamodule
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--max-epochs", type=int, default=80, help="Per-trial epoch cap (early stopping usually triggers sooner)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--study-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base_config = load_config(args.config)
    output_dir = args.output_dir or Path("outputs") / f"{base_config.run_name}_optuna"
    output_dir.mkdir(parents=True, exist_ok=True)
    study_name = args.study_name or f"{base_config.run_name}_optuna"

    store = swyft.ZarrStore(
        str(paths.store_path(base_config.run_name)), sync_path=str(paths.store_sync_path(base_config.run_name))
    ).get_sample_store()

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=5, n_min_trials=5)
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{output_dir / 'study.db'}",
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(
        lambda trial: run_trial(trial, base_config, store, output_dir, args.max_epochs),
        n_trials=args.n_trials,
    )

    best_params = study.best_trial.params
    print(f"Best trial: #{study.best_trial.number}, val_loss={study.best_value:.4f}")
    print(f"Best hyperparameters: {best_params}")

    final_config = copy.deepcopy(base_config)
    final_config.network.lr = best_params["lr"]
    final_config.network.weight_decay = best_params["weight_decay"]
    final_config.network.num_feat_param = best_params["num_feat_param"]
    final_config.network.n_layers = best_params["n_layers"]
    final_config.network.first_hidden_dim = best_params["first_hidden_dim"]
    final_config.network.width_ratio = best_params["width_ratio"]
    final_config.network.feature_mode = "split"
    final_config.network.analysis_mode = "ntot_shape"
    final_config.network.train_on = "soft"

    hparams_path = output_dir / "best_hyperparams.yaml"
    save_config(final_config, hparams_path)
    print(f"Optimal hyperparameters (ready-to-train config) written to {hparams_path}")

    # Install the winning checkpoint into the same run directory the search trained against
    # (same store, same run_name), under its own auto-numbered slot -- same convention
    # scripts/train.py uses, so this never collides with other training variants.
    best_ckpt_path = output_dir / "best_checkpoint.ckpt"
    slot = paths.next_checkpoint_slot(final_config.run_name, final_config.network.analysis_mode)
    final_checkpoint_dir = paths.checkpoint_dir(final_config.run_name, slot)
    final_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt_path, final_checkpoint_dir / best_ckpt_path.name)
    save_config(final_config, final_checkpoint_dir / "config.yaml")
    print(f"Best checkpoint installed at {final_checkpoint_dir / best_ckpt_path.name}")


if __name__ == "__main__":
    main()
