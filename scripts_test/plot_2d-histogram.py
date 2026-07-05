#!/usr/bin/env python3
"""Visualise the 2D soft-histogram summary statistic at a fixed (fiducial) cosmology
and astrophysics.

The 2D histogram has shape (n_frac_bins, n_dL_bins). Each row corresponds to a
log10(sigma_dL/dL) slice and is plotted as a separate 1D curve over log10(dL),
distinguished by linestyle and colour.

Run from the repository root:
    python scripts_test/plot_2d-histogram.py [--config <path>]
Writes scripts_test/plots_histograms/soft_histogram_2d_fiducial.png.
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


def _save(png_path: str) -> None:
    stem = os.path.splitext(png_path)[0]
    os.makedirs(os.path.dirname(png_path) or ".", exist_ok=True)
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.savefig(stem + ".pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved {png_path} and {stem}.pdf")


def plot_catalog(dL: np.ndarray, sigma_dL: np.ndarray, output: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(np.log10(dL), np.log10(sigma_dL / dL), s=2, alpha=0.3, linewidths=0, color="steelblue")
    ax.set_ylim(-2.5, -0.3)
    ax.set_xlabel(r"$\log_{10}(d_L/\rm{Mpc})$", fontsize=16, labelpad=10)
    ax.set_ylabel(r"$\log_{10}(\sigma_{d_L}/d_L)$", fontsize=18, labelpad=10)
    ax.tick_params(axis="both", which="major", labelsize=14)
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5))
    ax.set_title("Full catalogue", fontsize=17, pad=10)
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
    ax.set_title("Summary statistic", fontsize=17, pad=10)
    ax.set_xlabel(r"$\log_{10}(d_L/\rm{Mpc})$", fontsize=16, labelpad=10)
    ax.set_ylabel(r"$\rm{Counts}$", fontsize=18, labelpad=10)
    ax.set_xlim([bins_logdL[0], bins_logdL[-1]])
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
        default="scripts_test/plots_histograms/soft_histogram_2d_fiducial.png",
    )
    args = parser.parse_args()

    setup_latex_style()

    config = load_config(args.config) if args.config else RunConfig()
    fid = config.fiducial
    print(f"Fiducial: Omega_m={fid.omega_m}, H0={fid.h0}, nu={fid.nu}, z_m={fid.z_m}, a={fid.a}, b={fid.b}")

    sim = build_simulator(config)
    hist_2d, dL, sigma_dL = get_2d_histogram(sim, config)
    print(f"Catalogue size: {len(dL)} events")
    print(f"2D histogram shape: {hist_2d.shape},  total counts: {hist_2d.sum():.0f}")

    stem, ext = os.path.splitext(args.output)
    plot_catalog(dL, sigma_dL, stem.replace("_fiducial", "_catalogue") + ext)
    plot_2d_histogram(hist_2d, sim, config, args.output)


if __name__ == "__main__":
    main()
