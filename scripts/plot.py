#!/usr/bin/env python
"""Plot corner / loss-curve / coverage diagnostics for a trained run.

--config must point at the config.yaml living inside a specific checkpoints/<slot>/
directory written by scripts/train.py (slot = "<analysis_mode>_<N>", or a legacy
un-suffixed "<analysis_mode>"). The checkpoint, csv log, and output plot for that
training run are all resolved from that same slot, so different --variant runs never
clash. Plots land in outputs/<run_name>/plots[_<N>]/.

Usage:
    python scripts/plot.py --config outputs/my_run/checkpoints/ntot_shape_1/config.yaml --mode corner
    python scripts/plot.py --config outputs/my_run/checkpoints/ntot_shape_1/config.yaml --mode loss
    python scripts/plot.py --config outputs/.../config.yaml --mode corner \\
        --observation mock_obs/obs_fiducial_swyft.npy --output outputs/.../corner_fresh_mock.png
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
from pathlib import Path

from dark_siren_sbi import paths
from dark_siren_sbi.config import load_config
from dark_siren_sbi.plotting import plot_corner_mode, plot_coverage_mode, plot_loss_mode


def _find_checkpoint(checkpoint_dir: Path) -> Path:
    ckpts = sorted(checkpoint_dir.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No .ckpt files found in {checkpoint_dir}")
    if len(ckpts) > 1:
        print(f"Multiple checkpoints found in {checkpoint_dir}; using {ckpts[-1].name}")
    return ckpts[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=["corner", "loss", "coverage"])
    parser.add_argument(
        "--checkpoint", type=Path, default=None, help="Override the auto-discovered checkpoint path"
    )
    parser.add_argument("--output", type=Path, default=None, help="Output image path")
    parser.add_argument(
        "--observation",
        type=Path,
        default=None,
        help="Corner mode only: plot against this swyft_sample .npy observation instead of "
        "config.mock_observation, without modifying the on-disk config",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    if args.observation is not None:
        config = copy.deepcopy(config)
        config.mock_observation = dataclasses.replace(
            config.mock_observation, path=str(args.observation), format="swyft_sample"
        )

    slot = args.config.parent.name
    variant = paths.slot_variant(slot, config.network.analysis_mode)
    output = args.output or paths.plots_dir(config.run_name, variant) / f"{config.network.analysis_mode}_{args.mode}.png"
    output.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "loss":
        csv_path = paths.csv_log_dir(config.run_name, slot) / "metrics.csv"
        plot_loss_mode(csv_path, output)
    else:
        checkpoint = args.checkpoint or _find_checkpoint(args.config.parent)
        if args.mode == "corner":
            plot_corner_mode(config, checkpoint, output)
        else:
            plot_coverage_mode(config, checkpoint, output)

    print(f"Saved {output}")


if __name__ == "__main__":
    main()
