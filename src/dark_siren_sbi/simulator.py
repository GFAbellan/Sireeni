from __future__ import annotations

import os
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import swyft
from scipy import stats

from dark_siren_sbi.config import RunConfig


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

    def get_histogram(self, z, astro=None):
        # Hard histogram in log_dL. Caches dL/sigma_dL for get_soft_histogram, which
        # swyft calls right after this in the same build() pass (same ordering the
        # notebook and plot_soft_histogram_scan.py rely on).
        _, dL_all, sigma_dL_all = self.get_darksirens_data(z, astro)
        self.dL = np.asarray(dL_all, dtype=np.float32)
        self.sigma_dL = np.asarray(sigma_dL_all, dtype=np.float32)
        log_dL = np.log10(self.dL)
        counts_dL_perbin, _ = np.histogram(log_dL, bins=self.bins_logdL, density=False)
        return counts_dL_perbin

    def get_soft_histogram(self, z):
        # Soft histogram in dL (errors are gaussian in dL, not log_dL).
        dL_bins = 10 ** self.bins_logdL
        cdf_upper = stats.norm.cdf(dL_bins[1:], loc=self.dL[:, None], scale=self.sigma_dL[:, None])
        cdf_lower = stats.norm.cdf(dL_bins[:-1], loc=self.dL[:, None], scale=self.sigma_dL[:, None])
        return (cdf_upper - cdf_lower).sum(axis=0)

    def get_Ntot(self, histogram):
        return histogram.sum()

    def build(self, graph):
        z = graph.node("z", self.sample_z)
        if self.sample_astro is not None:
            astro = graph.node("astro", self.sample_astro)
            histogram = graph.node("histogram", self.get_histogram, z, astro)
        else:
            histogram = graph.node("histogram", self.get_histogram, z)
        graph.node("soft_histogram", self.get_soft_histogram, z)
        graph.node("Ntot", self.get_Ntot, histogram)


def make_mock_observation(config: RunConfig, simulator: DarkSirenSimulator):
    """Build the observation Sample used by scripts/plot.py and scripts/train.py's coverage check."""
    mock_cfg = config.mock_observation

    if mock_cfg.path is not None:
        if mock_cfg.format == "swyft_sample":
            return np.load(mock_cfg.path, allow_pickle=True).item()
        if mock_cfg.format == "dl_dlerror_txt":
            dL_mcmc, dL_error_mcmc = np.loadtxt(mock_cfg.path, usecols=(0, 1), unpack=True, skiprows=1)
            bins_logdL = simulator.bins_logdL
            log_dL_mcmc = np.log10(dL_mcmc)
            hist_mcmc, _ = np.histogram(log_dL_mcmc, bins=bins_logdL, density=False)
            dL_bins = 10 ** bins_logdL
            cdf_upper = stats.norm.cdf(dL_bins[1:], loc=dL_mcmc[:, None], scale=dL_error_mcmc[:, None])
            cdf_lower = stats.norm.cdf(dL_bins[:-1], loc=dL_mcmc[:, None], scale=dL_error_mcmc[:, None])
            soft_hist_mcmc = (cdf_upper - cdf_lower).sum(axis=0)
            return swyft.Sample(
                dict(histogram=hist_mcmc, soft_histogram=soft_hist_mcmc, Ntot=hist_mcmc.sum())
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
