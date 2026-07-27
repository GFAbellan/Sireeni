#!/usr/bin/env python3
"""Visualise the 2D soft-histogram summary statistic at a fixed (fiducial) cosmology
and astrophysics.

The 2D histogram has shape (n_frac_bins, n_dL_bins). Each row corresponds to a
log10(sigma_dL/dL) slice and is plotted as a separate 1D curve over log10(dL),
distinguished by linestyle and colour.

Run from the repository root:
    python scripts_test/plot_2d-histogram.py [--config <path>]
Writes scripts_test/plots_histograms/soft_histogram_2d_fiducial.pdf.
"""
from __future__ import annotations

import argparse
import copy
import os

import matplotlib.pyplot as plt
import numpy as np

from dark_siren_sbi.config import AstroPriorConfig, RunConfig, load_config
from dark_siren_sbi.plotting import setup_latex_style
from dark_siren_sbi.simulator import DarkSirenSimulator



def build_simulator(config: RunConfig) -> DarkSirenSimulator:
    # Force all four astro params to be "inferred" so the astro graph node is built;
    # we always call sample(conditions=...) and override them anyway.
    cfg = copy.deepcopy(config)
    fid = cfg.fiducial
    spread = 0.3
    cfg.astro = AstroPriorConfig(
        nu=[fid.nu * (1 - spread), fid.nu * (1 + spread)],
        z_m=[fid.z_m * (1 - spread), fid.z_m * (1 + spread)],
        a=[fid.a * (1 - spread), fid.a * (1 + spread)],
        b=[fid.b * (1 - spread), fid.b * (1 + spread)],
    )
    return DarkSirenSimulator(cfg)


def get_2d_histogram(sim: DarkSirenSimulator, config: RunConfig):
    fid = config.fiducial
    z = np.array([fid.omega_m, fid.h0], dtype=np.float32)
    astro = np.array([fid.nu, fid.z_m, fid.a, fid.b], dtype=np.float32)
    sample = sim.sample(conditions={"z": z, "astro": astro})
    # sim.dL and sim.sigma_dL are cached by get_Ntot during sample()
    return np.asarray(sample["soft_histogram_2d"]), sim.dL.copy(), sim.sigma_dL.copy()


def get_catalog_all_events(config: RunConfig):
    """Call darksirens with SNR_min=0 to get all generated events before any
    threshold cut, then build a boolean mask for those passing the configured
    SNR threshold.  Returns (dL_all, sigma_dL_all, detected_mask, snr_threshold).
    """
    from contextlib import redirect_stderr, redirect_stdout

    from darksirens.mock_maker import compute_GWmock

    fid = config.fiducial
    specs_cfg = config.darksirens_specs
    snr_threshold = specs_cfg.snr_min

    cosmopars = {"Omega_m": float(fid.omega_m), "H0": float(fid.h0)}
    specs = {
        "survey": specs_cfg.survey,
        "z_min": specs_cfg.z_min,
        "z_max": specs_cfg.z_max,
        "Tobs": specs_cfg.tobs,
        "SNR_min": 0,  # request all events; we apply the threshold manually below
        "Ngw": config.simulation.n_samples,
        "include_lensing": specs_cfg.include_lensing,
        "data_spread": specs_cfg.data_spread,
    }
    ABHpars = {
        "ABHmass": fid.abh_mass,
        "nu": fid.nu,
        "z_m": fid.z_m,
        "a": fid.a,
        "b": fid.b,
        "add_popIII": fid.add_pop_iii,
        "MD": fid.md,
    }
    PBHpars = {"PBHmass": 10, "clustering": "no", "fPBH": 1.0e-9}
    with open(os.devnull, "w") as devnull, redirect_stdout(devnull), redirect_stderr(devnull):
        data = compute_GWmock(cosmopars, "mixed", ABHpars, PBHpars, specs)

    dL_all = np.asarray(data.mock["dL"], dtype=np.float64)
    sigma_dL_all = np.asarray(data.mock["dL_error"], dtype=np.float64)
    snr_all = np.asarray(data.mock["SNR"], dtype=np.float64)
    detected_mask = snr_all >= snr_threshold
    return dL_all, sigma_dL_all, detected_mask, snr_threshold


def _save(path: str) -> None:
    stem = os.path.splitext(path)[0]
    pdf_path = stem + ".pdf"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.savefig(pdf_path, bbox_inches="tight",dpi=300)
    plt.close()
    print(f"Saved {pdf_path}")


def plot_catalog(
    dL_all: np.ndarray,
    sigma_dL_all: np.ndarray,
    detected_mask: np.ndarray,
    snr_threshold: float,
    output: str,
) -> None:
    log_dL = np.log10(dL_all)
    log_frac = np.log10(sigma_dL_all / dL_all)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(
        log_dL, log_frac,
        s=18, alpha=0.2, linewidths=0, color="steelblue", marker="o",
        label="Generated", rasterized=True
    )
    ax.scatter(
        log_dL[detected_mask], log_frac[detected_mask],
        s=5, alpha=0.7, linewidths=0, color="crimson", marker="o",
        label=rf"Detected (SNR $> {snr_threshold:.0f}$)", rasterized=True
    )

    ax.set_xlim([2.3, 5.2])
    ax.set_ylim(-2.5, -0.3)
    ax.set_xlabel(r"$\log_{10}(d_L/\rm{Mpc})$", fontsize=16, labelpad=10)
    ax.set_ylabel(r"$\log_{10}(\sigma_{d_L}/d_L)$", fontsize=18, labelpad=10)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
    ax.set_title("Full catalogue", fontsize=22, pad=10)
    ax.legend(
        fontsize=14,
        loc="lower right",
        frameon=False,
        markerscale=2,
    )
    plt.tight_layout()
    _save(output)


def plot_2d_histogram(hist_2d: np.ndarray, sim: DarkSirenSimulator, config: RunConfig, output: str) -> None:
    bins_logdL = sim.bins_logdL
    bins_logfrac = sim.bins_logfrac
    bin_centers = 0.5 * (bins_logdL[:-1] + bins_logdL[1:])
    n_frac_bins = hist_2d.shape[0]
    colors = plt.get_cmap("viridis")(np.linspace(0.15, 0.85, n_frac_bins))

    fig, ax = plt.subplots(figsize=(6, 5))

    for f in range(n_frac_bins):
        lo, hi = bins_logfrac[f], bins_logfrac[f + 1]
        label = rf"$[{lo:.1f},\,{hi:.1f}]$"
        # Mask exact zeros so matplotlib doesn't take log(0) → -inf warning
        data = np.where(hist_2d[f] > 0, hist_2d[f], np.nan)
        ax.step(
            bins_logdL[:-1],
            data,
            where="post",
            color=colors[f],
            linewidth=1.2,
            label=label,
        )

    ax.set_yscale("log")
    ax.set_ylim(bottom=1e0, top=1e3)
    ax.set_title("Summary statistic", fontsize=22, pad=10)
    ax.set_xlabel(r"$\log_{10}(d_L/\rm{Mpc})$", fontsize=16, labelpad=10)
    ax.set_ylabel(r"$\rm{Counts}$", fontsize=18, labelpad=10)
    ax.set_xlim([2.3, 5.2])
    ax.tick_params(axis="both", which="major", labelsize=14)
    leg = ax.legend(
        title=r"$\log_{10}(\sigma_{d_L}/d_L) \in$",
        title_fontsize=13,
        fontsize=13,
        loc="upper left",
        ncols=1,
        frameon=False,
    )
    leg.get_title().set_position((0, 6))

    plt.tight_layout()
    _save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=str, default=None, help="RunConfig YAML; defaults use built-in fiducial values")
    parser.add_argument(
        "--output",
        type=str,
        default="scripts_test/plots_histograms/soft_histogram_2d_fiducial.pdf",
    )
    args = parser.parse_args()

    setup_latex_style()

    config = load_config(args.config) if args.config else RunConfig()
    fid = config.fiducial
    print(f"Fiducial: Omega_m={fid.omega_m}, H0={fid.h0}, nu={fid.nu}, z_m={fid.z_m}, a={fid.a}, b={fid.b}")

    sim = build_simulator(config)
    hist_2d, dL, sigma_dL = get_2d_histogram(sim, config)
    print(f"Detected catalogue size: {len(dL)} events")
    print(f"2D histogram shape: {hist_2d.shape},  total counts: {hist_2d.sum():.0f}")

    print("Generating full catalogue (SNR_min=0) for scatter plot...")
    dL_all, sigma_dL_all, detected_mask, snr_threshold = get_catalog_all_events(config)
    print(f"All generated events: {len(dL_all)},  detected (SNR>{snr_threshold:.0f}): {detected_mask.sum()}")

    stem, ext = os.path.splitext(args.output)
    plot_catalog(dL_all, sigma_dL_all, detected_mask, snr_threshold, stem.replace("_fiducial", "_catalogue") + ext)
    plot_2d_histogram(hist_2d, sim, config, args.output)


if __name__ == "__main__":
    main()
