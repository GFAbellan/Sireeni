from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Optional, Union

import numpy as np
import yaml

ASTRO_PARAM_NAMES = ("nu", "z_m", "a", "b")
COSMO_PARAM_NAMES = ("omega_m", "h0")

# LaTeX display labels, keyed by config field name. "Omega_m"/"H0" (capitalized,
# matching the existing getdist MCMC chains' parameter names) are kept separately
# in plotting.py since they're a chain-naming convention, not a display label.
PARAM_LABELS = {
    "omega_m": r"$\Omega_m$",
    "h0": r"$H_0 \, \, [\rm{km}/\rm{s}/\rm{Mpc}]$",
    "nu": r"$\nu$",
    "z_m": r"$z_m$",
    "a": r"$a$",
    "b": r"$b$",
}


@dataclasses.dataclass
class CosmoPriorConfig:
    omega_m: list = dataclasses.field(default_factory=lambda: [0.2, 0.45])
    h0: list = dataclasses.field(default_factory=lambda: [60, 76])


@dataclasses.dataclass
class AstroPriorConfig:
    # Any field left null is held fixed at its FiducialConfig value instead of being inferred.
    nu: Optional[list] = None
    z_m: Optional[list] = None
    a: Optional[list] = None
    b: Optional[list] = None

    def inferred_names(self) -> list:
        return [name for name in ASTRO_PARAM_NAMES if getattr(self, name) is not None]

    def is_inferred(self) -> bool:
        return bool(self.inferred_names())


@dataclasses.dataclass
class FiducialConfig:
    omega_m: float = 0.32
    h0: float = 67.0
    nu: float = 0.178
    z_m: float = 2.0
    a: float = 2.37
    b: float = 1.8
    abh_mass: float = 7
    add_pop_iii: bool = True
    md: bool = False


@dataclasses.dataclass
class DarksirensSpecsConfig:
    survey: str = "ET-D"
    z_min: float = 0.001
    z_max: float = 10
    tobs: float = 1
    snr_min: float = 12
    include_lensing: bool = False
    data_spread: bool = True


@dataclasses.dataclass
class MockObservationConfig:
    path: Optional[str] = None
    format: str = "swyft_sample"  # swyft_sample (.npy dict) | dl_dlerror_txt (2-col text)
    generate_from_fiducial: bool = True  # used only if path is null


@dataclasses.dataclass
class HistogramConfig:
    n_bins: int = 200
    log_dl_min: float = 2.0
    log_dl_max: float = 5.5
    # Fractional-distance-error axis for the joint (dL, sigma_dL/dL) 2D soft histogram
    # (network.analysis_mode == "ntot_shape"); unused for ntot mode.
    n_frac_bins: int = 5
    log_frac_min: float = -2.5
    log_frac_max: float = -0.3


@dataclasses.dataclass
class SimulationConfig:
    n_samples: int = 50000
    n_jobs: int = 70
    batch_size: int = 64


@dataclasses.dataclass
class NetworkConfig:
    analysis_mode: str = "ntot_shape"  # ntot | ntot_shape -- what data feeds the network
    feature_mode: str = "shared"  # shared | split -- how compressed features feed the estimators
    lr: float = 2.3156353918540087e-4
    weight_decay: float = 2.4805278439245882e-6
    num_features: int = 8  # output width of the compression MLP -- used only if feature_mode == shared
    num_feat_param: int = 1  # features per parameter -- used only if feature_mode == split
    n_layers: int = 3
    first_hidden_dim: int = 256
    width_ratio: float = 0.893655174889312
    dropout_rate: float = 0.2
    num_blocks: int = 4


@dataclasses.dataclass
class TrainingConfig:
    batch_size: int = 64
    num_workers: int = 3
    val_fraction: float = 0.2
    max_epochs: int = -1
    accelerator: str = "auto"  # auto | gpu | cpu


@dataclasses.dataclass
class McmcOverlayConfig:
    chain_path: Optional[str] = None  # "auto" resolves per analysis_mode in scripts/plot.py
    ignore_rows: float = 0.3
    # smooth_scale_1D/2D are not configurable here: they are tuned per getdist
    # chain (see plotting.py's _MCMC_SMOOTH_BY_MODE) and hardcoded per analysis_mode.


@dataclasses.dataclass
class RunConfig:
    run_name: str = "my_run"
    seed: int = 0
    cosmo: CosmoPriorConfig = dataclasses.field(default_factory=CosmoPriorConfig)
    astro: AstroPriorConfig = dataclasses.field(default_factory=AstroPriorConfig)
    fiducial: FiducialConfig = dataclasses.field(default_factory=FiducialConfig)
    darksirens_specs: DarksirensSpecsConfig = dataclasses.field(default_factory=DarksirensSpecsConfig)
    mock_observation: MockObservationConfig = dataclasses.field(default_factory=MockObservationConfig)
    histogram: HistogramConfig = dataclasses.field(default_factory=HistogramConfig)
    simulation: SimulationConfig = dataclasses.field(default_factory=SimulationConfig)
    network: NetworkConfig = dataclasses.field(default_factory=NetworkConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)
    mcmc_overlay: McmcOverlayConfig = dataclasses.field(default_factory=McmcOverlayConfig)


def inferred_param_names(config: RunConfig) -> list:
    """Cosmological parameters (Omega_m, H0) are always inferred; astro
    parameters are inferred only when their prior is non-null. Order matches
    the column order of the "z" and "astro" graph nodes built by
    DarkSirenSimulator, so this is the single source of truth for both."""
    return list(COSMO_PARAM_NAMES) + config.astro.inferred_names()


def param_bounds(config: RunConfig) -> np.ndarray:
    bounds = []
    for name in inferred_param_names(config):
        section = config.cosmo if name in COSMO_PARAM_NAMES else config.astro
        bounds.append(getattr(section, name))
    return np.array(bounds, dtype=np.float64)


def param_fiducial(config: RunConfig) -> np.ndarray:
    return np.array(
        [getattr(config.fiducial, name) for name in inferred_param_names(config)], dtype=np.float64
    )


def param_labels(config: RunConfig) -> list:
    return [PARAM_LABELS[name] for name in inferred_param_names(config)]


_SECTION_TYPES = {
    "cosmo": CosmoPriorConfig,
    "astro": AstroPriorConfig,
    "fiducial": FiducialConfig,
    "darksirens_specs": DarksirensSpecsConfig,
    "mock_observation": MockObservationConfig,
    "histogram": HistogramConfig,
    "simulation": SimulationConfig,
    "network": NetworkConfig,
    "training": TrainingConfig,
    "mcmc_overlay": McmcOverlayConfig,
}


def load_config(path: Union[str, Path]) -> RunConfig:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    kwargs = {}
    for key, value in raw.items():
        if key in _SECTION_TYPES and isinstance(value, dict):
            kwargs[key] = _SECTION_TYPES[key](**value)
        else:
            kwargs[key] = value
    return RunConfig(**kwargs)


def save_config(config: RunConfig, path: Union[str, Path]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(dataclasses.asdict(config), f, sort_keys=False)


def resolve_accelerator(training: TrainingConfig) -> str:
    if training.accelerator == "auto":
        import torch

        return "gpu" if torch.cuda.is_available() else "cpu"
    return training.accelerator
