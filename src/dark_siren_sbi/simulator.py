from __future__ import annotations

import os
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import swyft
from scipy import stats

from dark_siren_sbi.config import RunConfig


def _soft_dl_weights(dL: np.ndarray, sigma_dL: np.ndarray, bins_logdL: np.ndarray) -> np.ndarray:
    """(n_events, n_dL_bins) per-event Gaussian-CDF soft bin weights (errors are
    gaussian in dL, not log_dL)."""
    dL_bins = 10**bins_logdL
    cdf_upper = stats.norm.cdf(dL_bins[1:], loc=dL[:, None], scale=sigma_dL[:, None])
    cdf_lower = stats.norm.cdf(dL_bins[:-1], loc=dL[:, None], scale=sigma_dL[:, None])
    return cdf_upper - cdf_lower


def _joint_soft_histogram(
    dL: np.ndarray, sigma_dL: np.ndarray, bins_logdL: np.ndarray, bins_logfrac: np.ndarray
) -> np.ndarray:
    """(n_frac_bins, n_dL_bins) joint histogram: soft-binned in dL (same kernel as
    _soft_dl_weights), hard-binned in log10(sigma_dL/dL). Keeps the per-event
    distance/precision correlation that summing straight to a 1D dL histogram
    discards. Events with log10(sigma_dL/dL) outside the bin range land in the
    nearest edge bin."""
    dl_weights = _soft_dl_weights(dL, sigma_dL, bins_logdL)
    log_frac = np.log10(sigma_dL / dL)
    frac_idx = np.clip(np.digitize(log_frac, bins_logfrac) - 1, 0, len(bins_logfrac) - 2)

    n_frac_bins = len(bins_logfrac) - 1
    joint = np.zeros((n_frac_bins, dl_weights.shape[1]), dtype=np.float32)
    for f in range(n_frac_bins):
        sel = frac_idx == f
        if sel.any():
            joint[f] = dl_weights[sel].sum(axis=0)
    return joint


class DarkSirenSimulator(swyft.Simulator):
    """swyft.Simulator for the ET dark-siren forward model.

    Always samples z = (Omega_m, H0). Additionally samples an `astro` node
    over whichever of (nu, z_m, a, b) config.astro marks as inferred; any
    parameter left out is held fixed at its fiducial value inside
    get_darksirens_data(). This generalizes both the notebook's Simulator
    (no astro node) and plot_soft_histogram_scan.py's Simulator (always a
    full 4-dim astro node).
    """

    def __init__(self, config: RunConfig, bounds=None):
        super().__init__()
        self.config = config
        self.transform_samples = swyft.to_numpy32

        cosmo = config.cosmo
        low = np.array([cosmo.omega_m[0], cosmo.h0[0]], dtype=np.float64)
        width = np.array(
            [cosmo.omega_m[1] - cosmo.omega_m[0], cosmo.h0[1] - cosmo.h0[0]], dtype=np.float64
        )
        self.sample_z = swyft.RectBoundSampler(stats.uniform(low, width), bounds=bounds)

        self.astro_names = config.astro.inferred_names()
        if self.astro_names:
            lims = np.array(
                [getattr(config.astro, name) for name in self.astro_names], dtype=np.float64
            )
            astro_low = lims[:, 0]
            astro_width = lims[:, 1] - lims[:, 0]
            self.sample_astro = swyft.RectBoundSampler(stats.uniform(astro_low, astro_width), bounds=bounds)
        else:
            self.sample_astro = None

        self.bins_logdL = np.linspace(
            config.histogram.log_dl_min, config.histogram.log_dl_max, config.histogram.n_bins + 1
        )
        self.bins_logfrac = np.linspace(
            config.histogram.log_frac_min, config.histogram.log_frac_max, config.histogram.n_frac_bins + 1
        )

    def get_darksirens_data(self, z, astro=None):
        from darksirens.mock_maker import compute_GWmock

        Omega_m, H0 = z
        fid = self.config.fiducial
        astro_values = {"nu": fid.nu, "z_m": fid.z_m, "a": fid.a, "b": fid.b}
        if astro is not None:
            astro_values.update(zip(self.astro_names, astro))

        cosmopars = {"Omega_m": float(Omega_m), "H0": float(H0)}
        specs_cfg = self.config.darksirens_specs
        specs = {
            "survey": specs_cfg.survey,
            "z_min": specs_cfg.z_min,
            "z_max": specs_cfg.z_max,
            "Tobs": specs_cfg.tobs,
            "SNR_min": specs_cfg.snr_min,
            "Ngw": self.config.simulation.n_samples,
            "include_lensing": specs_cfg.include_lensing,
            "data_spread": specs_cfg.data_spread,
        }
        ABHpars = {
            "ABHmass": fid.abh_mass,
            "nu": astro_values["nu"],
            "z_m": astro_values["z_m"],
            "a": astro_values["a"],
            "b": astro_values["b"],
            "add_popIII": fid.add_pop_iii,
            "MD": fid.md,
        }
        PBHpars = {"PBHmass": 10, "clustering": "no", "fPBH": 1.0e-9}  # PBH effects negligible at this fPBH
        progenitor = "mixed"
        with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
            data = compute_GWmock(cosmopars, progenitor, ABHpars, PBHpars, specs)
        return data.mock["z"], data.mock["dL"], data.mock["dL_error"]

    def get_Ntot(self, z, astro=None):
        # Fetches darksirens data, caches dL/sigma_dL for get_soft_histogram_2d, returns Ntot.
        _, dL_all, sigma_dL_all = self.get_darksirens_data(z, astro)
        self.dL = np.asarray(dL_all, dtype=np.float32)
        self.sigma_dL = np.asarray(sigma_dL_all, dtype=np.float32)
        return np.int64(len(self.dL))

    def get_soft_histogram_2d(self, Ntot):
        # Ntot argument ensures get_Ntot (the data fetch) runs first via swyft's graph.
        return _joint_soft_histogram(self.dL, self.sigma_dL, self.bins_logdL, self.bins_logfrac)

    def build(self, graph):
        z = graph.node("z", self.sample_z)
        if self.sample_astro is not None:
            astro = graph.node("astro", self.sample_astro)
            Ntot = graph.node("Ntot", self.get_Ntot, z, astro)
        else:
            Ntot = graph.node("Ntot", self.get_Ntot, z)
        graph.node("soft_histogram_2d", self.get_soft_histogram_2d, Ntot)


def make_mock_observation(config: RunConfig, simulator: DarkSirenSimulator):
    """Build the observation Sample used by scripts/plot.py and scripts/train.py's coverage check."""
    mock_cfg = config.mock_observation

    if mock_cfg.path is not None:
        if mock_cfg.format == "swyft_sample":
            return np.load(mock_cfg.path, allow_pickle=True).item()
        if mock_cfg.format == "dl_dlerror_txt":
            dL_mcmc, dL_error_mcmc = np.loadtxt(mock_cfg.path, usecols=(0, 1), unpack=True, skiprows=1)
            soft_hist_2d_mcmc = _joint_soft_histogram(
                dL_mcmc, dL_error_mcmc, simulator.bins_logdL, simulator.bins_logfrac
            )
            return swyft.Sample(
                dict(
                    soft_histogram_2d=soft_hist_2d_mcmc,
                    Ntot=np.int64(len(dL_mcmc)),
                )
            )
        raise ValueError(f"Unknown mock_observation.format: {mock_cfg.format!r}")

    if not mock_cfg.generate_from_fiducial:
        raise ValueError("mock_observation.path is null and generate_from_fiducial is false")

    fid = config.fiducial
    conditions = {"z": np.array([fid.omega_m, fid.h0], dtype=np.float32)}
    if simulator.astro_names:
        conditions["astro"] = np.array(
            [getattr(fid, name) for name in simulator.astro_names], dtype=np.float32
        )
    return simulator.sample(conditions=conditions)
