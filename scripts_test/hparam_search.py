"""Optuna hyperparameter search for DarkSirenNetwork against an existing filled ZarrStore.

Three search modes:

  Default (architecture search): searches num_feat_param, n_layers, first_hidden_dim,
  width_ratio. lr, weight_decay, dropout_rate taken unchanged from --config.

  --fix-architecture (regularization search): architecture is frozen at the values in
  --config; searches lr, weight_decay, dropout_rate to close the train/val gap.
  Use this after an architecture search to tune regularization for the winning
  architecture without re-exploring the full joint space.

  --joint: searches architecture AND lr/weight_decay/dropout_rate simultaneously.
  Use when both are unknown, e.g. a new run where the tuned LR may be wrong.

Only the single best trial's checkpoint is kept; per-trial scratch artifacts are deleted
as soon as each trial finishes. Resumable: rerunning with the same --output-dir continues
the same Optuna study via its sqlite storage.

Usage:
    # Architecture search (lr fixed from config)
    python scripts_test/hparam_search.py --config configs/100k_cosmo+astro.yaml --n-trials 30

    # Regularization search (fix architecture at values already in config)
    python scripts_test/hparam_search.py --config outputs/.../checkpoints/ntot_shape_3/config.yaml \\
        --fix-architecture --n-trials 30 --study-name reg_search

    # Joint search (architecture + lr/weight_decay/dropout)
    python scripts_test/hparam_search.py --config configs/100k_cosmo_only.yaml \\
        --joint --n-trials 50 --study-name joint_search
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


def suggest_config(trial: optuna.trial.Trial, base_config, fix_architecture: bool, joint: bool):
    config = copy.deepcopy(base_config)
    net = config.network
    if fix_architecture:
        # Architecture frozen at base_config values; search regularization only.
        net.lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        net.weight_decay = trial.suggest_float("weight_decay", 1e-5, 1e-2, log=True)
        net.dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.6)
    elif joint:
        # Joint search: architecture + lr simultaneously. weight_decay and dropout_rate
        # are fixed at their base_config values.
        net.num_feat_param = trial.suggest_int("num_feat_param", 1, 8)
        net.n_layers = trial.suggest_int("n_layers", 1, 4)
        net.first_hidden_dim = trial.suggest_int("first_hidden_dim", 64, 512, step=64)
        net.width_ratio = trial.suggest_float("width_ratio", 0.5, 0.95)
        net.lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
    else:
        # Architecture search; lr/weight_decay/dropout taken unchanged from base_config.
        net.num_feat_param = trial.suggest_int("num_feat_param", 1, 8)
        net.n_layers = trial.suggest_int("n_layers", 2, 5)
        # Upper ceiling 1024: ntot_shape's flattened 2D histogram has ~1001 input
        # features, so first_hidden_dim=512 is already a bottleneck at that end.
        net.first_hidden_dim = trial.suggest_int("first_hidden_dim", 64, 1024, step=64)
        net.width_ratio = trial.suggest_float("width_ratio", 0.5, 0.95)
    return config


def run_trial(trial, base_config, store, output_dir, max_epochs, fix_architecture, joint):
    config = suggest_config(trial, base_config, fix_architecture, joint)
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

        # Also log train loss at the best val_loss epoch for gap diagnostics.
        train_loss = trainer.callback_metrics.get("train_loss_epoch")
        if train_loss is not None:
            tl = train_loss.item()
            print(f"Trial {trial.number}: val_loss={val_loss:.4f}, train_loss≈{tl:.4f}, gap={tl - val_loss:.4f}")
        else:
            print(f"Trial {trial.number}: val_loss={val_loss:.4f}, train_loss=n/a")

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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--n-trials", type=int, default=30)
    parser.add_argument("--max-epochs", type=int, default=80, help="Per-trial epoch cap (early stopping usually triggers sooner)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--study-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fix-architecture", action="store_true",
                        help="Freeze architecture at config values; search lr, weight_decay, dropout_rate instead")
    parser.add_argument("--joint", action="store_true",
                        help="Search architecture AND lr/weight_decay/dropout simultaneously")
    args = parser.parse_args()

    base_config = load_config(args.config)
    if args.fix_architecture:
        suffix = "_reg_optuna"
    elif args.joint:
        suffix = "_joint_optuna"
    else:
        suffix = "_optuna"
    output_dir = args.output_dir or Path("outputs") / f"{base_config.run_name}{suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    study_name = args.study_name or f"{base_config.run_name}{suffix}"

    store = swyft.ZarrStore(
        str(paths.store_path(base_config.run_name)), sync_path=str(paths.store_sync_path(base_config.run_name))
    ).get_sample_store()

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    # More warmup steps for regularization search: regularization effects take longer
    # to manifest than architecture effects, so prune later to avoid discarding good trials.
    n_warmup = 15 if args.fix_architecture else 5
    pruner = optuna.pruners.MedianPruner(n_warmup_steps=n_warmup, n_min_trials=5)
    study = optuna.create_study(
        study_name=study_name,
        storage=f"sqlite:///{output_dir / 'study.db'}",
        load_if_exists=True,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )
    study.optimize(
        lambda trial: run_trial(trial, base_config, store, output_dir, args.max_epochs, args.fix_architecture, args.joint),
        n_trials=args.n_trials,
    )

    best_params = study.best_trial.params
    print(f"Best trial: #{study.best_trial.number}, val_loss={study.best_value:.4f}")
    print(f"Best hyperparameters: {best_params}")

    final_config = copy.deepcopy(base_config)
    if args.fix_architecture:
        final_config.network.lr = best_params["lr"]
        final_config.network.weight_decay = best_params["weight_decay"]
        final_config.network.dropout_rate = best_params["dropout_rate"]
    elif args.joint:
        final_config.network.num_feat_param = best_params["num_feat_param"]
        final_config.network.n_layers = best_params["n_layers"]
        final_config.network.first_hidden_dim = best_params["first_hidden_dim"]
        final_config.network.width_ratio = best_params["width_ratio"]
        final_config.network.lr = best_params["lr"]
    else:
        final_config.network.num_feat_param = best_params["num_feat_param"]
        final_config.network.n_layers = best_params["n_layers"]
        final_config.network.first_hidden_dim = best_params["first_hidden_dim"]
        final_config.network.width_ratio = best_params["width_ratio"]

    hparams_path = output_dir / "best_hyperparams.yaml"
    save_config(final_config, hparams_path)
    print(f"Optimal hyperparameters (ready-to-train config) written to {hparams_path}")

    best_ckpt_path = output_dir / "best_checkpoint.ckpt"
    slot = paths.next_checkpoint_slot(final_config.run_name, final_config.network.analysis_mode)
    final_checkpoint_dir = paths.checkpoint_dir(final_config.run_name, slot)
    final_checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_ckpt_path, final_checkpoint_dir / best_ckpt_path.name)
    save_config(final_config, final_checkpoint_dir / "config.yaml")
    print(f"Best checkpoint installed at {final_checkpoint_dir / best_ckpt_path.name}")


if __name__ == "__main__":
    main()
