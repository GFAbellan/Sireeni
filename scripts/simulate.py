#!/usr/bin/env python
"""Fill a ZarrStore with simulations, in parallel via joblib.

Usage:
    python scripts/simulate.py --config configs/default.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dark_siren_sbi import paths
from dark_siren_sbi.config import load_config
from dark_siren_sbi.store_utils import fill_store_parallel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--n-samples", type=int, default=None, help="Override simulation.n_samples")
    parser.add_argument("--n-jobs", type=int, default=None, help="Override simulation.n_jobs")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.n_samples is not None:
        config.simulation.n_samples = args.n_samples
    if args.n_jobs is not None:
        config.simulation.n_jobs = args.n_jobs

    store_path = paths.store_path(config.run_name)
    store_sync_path = paths.store_sync_path(config.run_name)
    print(
        f"Filling store at {store_path} "
        f"(n_samples={config.simulation.n_samples}, n_jobs={config.simulation.n_jobs})"
    )
    fill_store_parallel(config, store_path, store_sync_path)
    print("Done.")


if __name__ == "__main__":
    main()
