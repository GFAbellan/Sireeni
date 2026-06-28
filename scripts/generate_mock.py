#!/usr/bin/env python
"""Generate a fresh mock observation from a run's fiducial cosmology, via swyft.

Builds a DarkSirenSimulator from --config and samples it at the config's fiducial
parameter values (the same path make_mock_observation() uses when
mock_observation.generate_from_fiducial is true), then saves the resulting
swyft.Sample to --output in the same format as the existing mock_obs/*.npy files
(loadable back via mock_observation.format: swyft_sample).

Usage:
    python scripts/generate_mock.py \\
        --config outputs/nbin200_100k_cosmo_astro/checkpoints/ntot_shape_2/config.yaml \\
        --output mock_obs/obs_fiducial_swyft.npy
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
from pathlib import Path

import numpy as np

from dark_siren_sbi.config import load_config
from dark_siren_sbi.simulator import DarkSirenSimulator, make_mock_observation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path, help="Run config to take the fiducial cosmology/simulator setup from")
    parser.add_argument("--output", required=True, type=Path, help="Output .npy path (e.g. mock_obs/obs_fiducial_swyft.npy)")
    args = parser.parse_args()

    config = load_config(args.config)
    config = copy.deepcopy(config)
    config.mock_observation = dataclasses.replace(config.mock_observation, path=None, generate_from_fiducial=True)

    simulator = DarkSirenSimulator(config)
    obs = make_mock_observation(config, simulator)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, obs, allow_pickle=True)
    print(f"Saved mock observation to {args.output}")


if __name__ == "__main__":
    main()
