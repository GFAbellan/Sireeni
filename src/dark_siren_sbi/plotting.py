from __future__ import annotations

import os
import shutil

import numpy as np
import swyft
import swyft.plot.plot  # noqa: F401 -- ensures the submodule attribute path resolves below
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

from dark_siren_sbi import paths
from dark_siren_sbi.config import (
    COSMO_PARAM_NAMES,
    RunConfig,
    inferred_param_names,
    param_bounds,
    param_fiducial,
    param_labels,
    resolve_accelerator,
)
from dark_siren_sbi.networks import load_network_from_checkpoint
from dark_siren_sbi.simulator import DarkSirenSimulator, make_mock_observation
from dark_siren_sbi.swyft_patches import apply_patches, set_swyft_filled

# getdist chain parameter-name convention for the existing cosmo-only MCMC chains
# (mcmc/mcmc_full, mcmc/mcmc_number); astro parameters have no established chain yet,
# so they default to their config field name unless/until one exists.
_GETDIST_PARNAME = {"omega_m": "Omega_m", "h0": "H0"}

_MCMC_CHAIN_BY_MODE = {
    "ntot_shape": "mcmc/mcmc_full/chain",
    "ntot": "mcmc/mcmc_number/chain",
}
_MCMC_SMOOTH_BY_MODE = {
    "ntot_shape": {"smooth_scale_1D": 0.9, "smooth_scale_2D": 0.8},
    "ntot": {"smooth_scale_1D": 10, "smooth_scale_2D": 2},
}
_MODE_TITLE = {
    "ntot_shape": "Number + Shape (SBI)",
    "ntot": "Number",
}
_MODE_TITLE_MCMC = {
    "ntot_shape": "Number + Shape",
    "ntot": "Number",
}
_COVERAGE_TITLE = {
    "ntot_shape": "Number + Shape",
    "ntot": "Number",
}
COLOR_SWYFT = "limegreen"
COLOR_SWYFT_LEGEND = "limegreen"
COLOR_MCMC = "indigo"
# Colors for _plot_corner_grid (ntot_shape / cosmo+astro)
COLOR_SWYFT_GRID = "limegreen"    # SBI when MCMC overlay present (non-filled)
COLOR_SWYFT_GRID_FIDUCIAL = "green"   # SBI when no MCMC overlay (filled)
COLOR_MCMC_GRID = "indigo"


def setup_latex_style():
    """Best-effort LaTeX styling, matching the source notebook's appearance
    when texlive is available; silently falls back to default matplotlib
    styling otherwise so this doesn't hard-fail off the original machine."""
    import matplotlib as mpl
    from matplotlib import rc

    texlive_bin = "/home/abellan/texlive/2025/bin/x86_64-linux"
    if os.path.isdir(texlive_bin) and texlive_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = texlive_bin + ":" + os.environ.get("PATH", "")

    if shutil.which("latex") is not None:
        rc("text", usetex=True)
        rc("font", **{"family": "serif", "serif": ["cmr10"]})
        mpl.rcParams["text.latex.preamble"] = r"\usepackage{{amsmath}}"


def _prior_samples(config: RunConfig, size: int) -> "swyft.Samples":
    """Builds a swyft.Samples prior batch with one key per graph node ("z", and
    "astro" when astro parameters are inferred), matching DarkSirenSimulator's
    node layout so it can be fed to trainer.infer()/test_coverage()."""
    bounds = param_bounds(config)
    low = bounds[:, 0]
    width = bounds[:, 1] - bounds[:, 0]
    full = stats.uniform(low, width).rvs(size=(size, len(low))).astype(np.float32)

    n_cosmo = len(COSMO_PARAM_NAMES)
    sample_dict = {"z": full[:, :n_cosmo]}
    if full.shape[1] > n_cosmo:
        sample_dict["astro"] = full[:, n_cosmo:]
    return swyft.Samples(**sample_dict)


def load_mcmc_overlay(config: RunConfig):
    """Loads the getdist MCMC chain configured for comparison, if any.

    Returns (samples, plotter) or (None, None) if mcmc_overlay.chain_path is
    null. "auto" resolves to the chain matching config.network.analysis_mode,
    mirroring how the notebook reassigns path_mcmc per section.
    """
    chain_path = config.mcmc_overlay.chain_path
    if chain_path == "auto":
        chain_path = _MCMC_CHAIN_BY_MODE[config.network.analysis_mode]
    if chain_path is None:
        return None, None

    from getdist import loadMCSamples, plots

    samples = loadMCSamples(
        chain_path,
        settings={
            "ignore_rows": config.mcmc_overlay.ignore_rows,
            **_MCMC_SMOOTH_BY_MODE[config.network.analysis_mode],
        },
    )
    plotter = plots.get_single_plotter(width_inch=8)
    plotter.settings.axes_labelsize = 18
    return samples, plotter


def _plot_single_panel(predictions, config: RunConfig, mcmc_samples, getdist_plotter, output_path):
    """Single-panel corner plot for analysis_mode == "ntot" with only Omega_m/H0
    inferred (no 1D marginals, mirrors the notebook's direct swyft.plot.plot._plot_2d
    call). Only valid for exactly 2 inferred parameters; the 5-parameter case always
    goes through _plot_corner_grid instead (see plot_corner_mode)."""
    import matplotlib.pyplot as plt

    fid = config.fiducial
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))

    # Call via the module attribute, not a `from ... import _plot_2d` binding, so this
    # always resolves to whatever apply_patches() last assigned (see swyft_patches.py).
    swyft.plot.plot._plot_2d(
        predictions,
        "omega_m",
        "h0",
        ax=ax,
        bins=100,
        smooth=0.66,
        linewidth=1.5,
        truth={"omega_m": fid.omega_m, "h0": fid.h0},
        cmap=None,
        color=COLOR_SWYFT,
    )

    labels = ["SBI"]
    colors = [COLOR_SWYFT]
    if mcmc_samples is not None:
        bounds = param_bounds(config)
        getdist_plotter.plot_2d(
            mcmc_samples,
            "Omega_m",
            "H0",
            ax=ax,
            colors=[COLOR_MCMC],
            lws=[1.5],
            alphas=[1.0],
            filled=True,
            lims=[bounds[0, 0], bounds[0, 1], bounds[1, 0], bounds[1, 1]],
        )
        labels = ["SBI", "HBI"]
        colors = [COLOR_SWYFT, COLOR_MCMC]

    ax.set_xlabel(r"$\Omega_m$", fontsize=18, labelpad=20)
    ax.set_ylabel(r"$H_0 \, \, [\rm{km}/\rm{s}/\rm{Mpc}]$", fontsize=18, labelpad=20)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="major", direction="in", labelsize=16, size=4)
    ax.tick_params(axis="both", which="minor", direction="in", labelsize=16, size=2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)

    handles = []
    for c in colors:
        lc = COLOR_SWYFT_LEGEND if c == COLOR_SWYFT else c
        if c == COLOR_MCMC:
            handles.append(Patch(facecolor=lc, edgecolor=lc))
        else:
            handles.append(Line2D([0], [0], color=lc, linewidth=1.5, linestyle="-"))
    ax.legend(handles[::-1], labels[::-1], fontsize=16, frameon=True, loc="upper right")
    ax.set_title("Number", fontsize=20, pad=15)

    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_corner_grid(predictions, config: RunConfig, mcmc_samples, getdist_plotter, mode_title, output_path):
    """NxN corner grid via swyft.plot_corner with an optional getdist overlay.
    N is 2 for the original Omega_m/H0-only case (analysis_mode == "ntot_shape")
    and grows to cover any additionally-inferred astro parameters (z_m, a, b)."""
    import itertools

    import matplotlib.pyplot as plt

    param_names = inferred_param_names(config)
    N_plot = len(param_names)
    # With only Omega_m/H0 inferred (N_plot == 2) the grid has no spare room, so the
    # title/legend/label sizing and placement below stays exactly as before; with astro
    # parameters also inferred (N_plot > 2) there's a large unused upper-right triangle
    # to use instead, and more panels to fit, so both get bumped up.
    has_astro = N_plot > 2
    fontsize_tick = 20
    label_fontsize = 28 if has_astro else 21
    plot_pars = [_GETDIST_PARNAME.get(name, name) for name in param_names]
    marginals = list(itertools.combinations(range(N_plot), 2))
    bounds = param_bounds(config)
    corner_labels = param_labels(config)
    truth = dict(zip(param_names, param_fiducial(config)))

    sbi_color = COLOR_SWYFT_GRID_FIDUCIAL if mcmc_samples is None else COLOR_SWYFT_GRID
    set_swyft_filled(mcmc_samples is None)
    fig, axes = plt.subplots(N_plot, N_plot, figsize=(3.5 * N_plot, 3.5 * N_plot))
    swyft.plot_corner(
        predictions,
        param_names,
        fig=fig,
        bins=100,
        smooth=(1.3 if mcmc_samples is None else 1.0) if has_astro else 0.66,
        linewidth=2.5,
        truth=truth,
        labels=corner_labels,
        label_args={"fontsize": label_fontsize, "labelpad": 10},
        contours_1d=False,
        cmap=None,
        color=sbi_color,
    )
    set_swyft_filled(False)
    # Set linewidths for diagonal panels: 2.5 for density curves, 1.5 for red truth lines.
    import matplotlib.colors as _mcolors
    for i in range(N_plot):
        for line in axes[i, i].lines:
            rgba = _mcolors.to_rgba(line.get_color())
            if rgba[0] > 0.8 and rgba[1] < 0.2 and rgba[2] < 0.2:  # red → truth line
                line.set_linewidth(1.5)
            else:
                line.set_linewidth(2.5)

    for i in range(N_plot):
        axes[i, i].minorticks_on()
        axes[i, i].tick_params(axis="both", which="major", direction="in", labelsize=fontsize_tick, size=6)
        axes[i, i].tick_params(
            axis="both", which="minor", direction="in", labelsize=fontsize_tick, size=3, left=False
        )
        if mcmc_samples is not None:
            getdist_plotter.plot_1d(
                mcmc_samples,
                plot_pars[i],
                ax=axes[i, i],
                colors=[COLOR_MCMC_GRID],
                lws=[2.5],
                alphas=[1.0],
                normalized="False",
                no_ylabel="True",
                lims=[bounds[i, 0], bounds[i, 1]],
            )

    for i, j in marginals:
        axes[j, i].minorticks_on()
        axes[j, i].tick_params(axis="both", which="major", direction="in", labelsize=fontsize_tick, size=6)
        axes[j, i].tick_params(axis="both", which="minor", direction="in", labelsize=fontsize_tick, size=3)
        if mcmc_samples is not None:
            getdist_plotter.plot_2d(
                mcmc_samples,
                plot_pars[i],
                plot_pars[j],
                ax=axes[j, i],
                colors=[COLOR_MCMC_GRID],
                lws=[1.5],
                alphas=[1.0],
                filled=True,
                lims=[bounds[i, 0], bounds[i, 1], bounds[j, 0], bounds[j, 1]],
            )

    # getdist's plot_1d/plot_2d overwrite axis labels with its own; restore swyft's.
    for i in range(N_plot):
        axes[N_plot - 1, i].set_xlabel(corner_labels[i], fontsize=label_fontsize, labelpad=20)
    for i in range(1, N_plot):
        axes[i, 0].set_ylabel(corner_labels[i], fontsize=label_fontsize, labelpad=20)

    for i in range(N_plot):
        axes[N_plot - 1, i].tick_params(
            axis="both", which="major", direction="out", labelsize=fontsize_tick, rotation=0, size=6
        )
        axes[N_plot - 1, i].tick_params(
            axis="both", which="minor", direction="out", labelsize=fontsize_tick, rotation=0, size=3
        )
        axes[N_plot - 1, i].minorticks_on()
    for i in range(1, N_plot):
        axes[i, 0].tick_params(
            axis="both", which="major", direction="out", labelsize=fontsize_tick, rotation=0, size=6
        )
        axes[i, 0].tick_params(
            axis="both", which="minor", direction="out", labelsize=fontsize_tick, rotation=0, size=3
        )
        axes[i, 0].minorticks_on()

    for i, j in marginals:
        for spine in axes[j, i].spines.values():
            spine.set_linewidth(1.5)
    for i in range(N_plot):
        for spine in axes[i, i].spines.values():
            spine.set_linewidth(1.5)

    labels = ["HBI", "SBI"] if mcmc_samples is not None else ["SBI"]
    if mcmc_samples is not None:
        grid_handles = [
            Patch(facecolor=COLOR_MCMC_GRID, edgecolor=COLOR_MCMC_GRID),
            Line2D([0], [0], color=sbi_color, linewidth=2.5, linestyle="-"),
        ]
    else:
        grid_handles = [Patch(facecolor=sbi_color, edgecolor=sbi_color, alpha=0.7)]
    if has_astro:
        # Plenty of blank (upper-right-triangle) panels to spare with astro params
        # included; put the title near the top of that triangle.
        title_box = axes[0, N_plot - 2].get_position()
        fig.text(
            title_box.x0 + title_box.width / 2,
            title_box.y0 + title_box.height / 2,
            mode_title,
            fontsize=34,
            color="black",
            ha="center",
            va="center",
        )
        if mcmc_samples is not None:
            legend_box = axes[min(1, N_plot - 2), N_plot - 1].get_position()
            fig.legend(
                grid_handles,
                labels,
                loc="center",
                bbox_to_anchor=(legend_box.x0 + legend_box.width / 2, legend_box.y0 + legend_box.height / 2),
                fontsize=28,
                frameon=True,
            )
    else:
        axes[0, N_plot - 1].legend(grid_handles, labels, loc="upper right", fontsize=20, frameon=True)
        fig.suptitle(mode_title, fontsize=26, color="black", y=0.95)

    # getdist's overlay adds unwanted ticks/labels in the middle subplots; strip them.
    if mcmc_samples is not None:
        for i in range(1, N_plot - 1):
            axes[N_plot - 1, i].set_ylabel(None)
            axes[N_plot - 1, i].set_yticklabels([])
            for j in range(i, N_plot - 1):
                axes[j, i].set_xlabel(None)
                axes[j, i].set_ylabel(None)
                axes[j, i].set_xticklabels([])
                axes[j, i].set_yticklabels([])
        for i in range(N_plot - 1):
            axes[i, 0].set_xlabel(None)
            axes[i, 0].set_xticklabels([])

    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_corner_mode(config: RunConfig, checkpoint_path, output_path):
    apply_patches()
    setup_latex_style()

    network = load_network_from_checkpoint(config, checkpoint_path)
    network.eval()

    simulator = DarkSirenSimulator(config)
    obs = make_mock_observation(config, simulator)
    prior_samples = _prior_samples(config, 1_000_000)

    trainer = swyft.SwyftTrainer(accelerator=resolve_accelerator(config.training), devices=1, logger=False)
    predictions = trainer.infer(network, obs, prior_samples)

    mcmc_samples, getdist_plotter = load_mcmc_overlay(config)

    mode = config.network.analysis_mode
    # The single-2D-panel layout only makes sense with exactly 2 inferred parameters;
    # with astro parameters also inferred, always use the full NxN corner grid.
    if mode == "ntot" and len(inferred_param_names(config)) == 2:
        _plot_single_panel(predictions, config, mcmc_samples, getdist_plotter, output_path)
    else:
        title = _MODE_TITLE_MCMC[mode] if mcmc_samples is not None else _MODE_TITLE[mode]
        _plot_corner_grid(predictions, config, mcmc_samples, getdist_plotter, title, output_path)


def plot_coverage_mode(config: RunConfig, checkpoint_path, output_path):
    import matplotlib.pyplot as plt

    setup_latex_style()
    network = load_network_from_checkpoint(config, checkpoint_path)
    network.eval()

    zarr_store = swyft.ZarrStore(
        str(paths.store_path(config.run_name)), sync_path=str(paths.store_sync_path(config.run_name))
    )
    # Don't blindly slice the raw tail: the store may be a symlinked, still-growing store
    # (e.g. resized via reset_length while a fill job is in progress), in which case the
    # last entries can have sim_status == 0 (unfilled zero-placeholders) and would silently
    # produce a degenerate coverage diagnostic.
    sim_status = zarr_store.root["meta"]["sim_status"][:]
    filled_idx = np.flatnonzero(sim_status == 1)[-500:]
    data = zarr_store.numpy()
    test_store = swyft.Samples({k: v[filled_idx] for k, v in data.items()})
    prior_samples = _prior_samples(config, 10_000)

    trainer = swyft.SwyftTrainer(accelerator=resolve_accelerator(config.training), devices=1, logger=False)
    coverage_samples = trainer.test_coverage(network, test_store, prior_samples)

    param_names = inferred_param_names(config)
    titles = param_labels(config)
    N_plot = len(param_names)
    fig, axes = plt.subplots(1, N_plot, figsize=(3 * N_plot, 4))
    for i in range(N_plot):
        swyft.plot_zz(coverage_samples, param_names[i], ax=axes[i], bins=100)
        axes[i].set_title(titles[i], fontsize=22)

    for i in range(1, N_plot):
        axes[i].set_ylabel(None)
        axes[i].set_yticklabels([])
    for i in range(N_plot):
        axes[i].set_xlabel(r"Nominal credibility ($z_p$)", fontsize=16)
    axes[0].set_ylabel(r"Empirical coverage ($z_p$)", fontsize=16, labelpad=10)

    for i in range(N_plot):
        for spine in axes[i].spines.values():
            spine.set_linewidth(1.5)
        axes[i].minorticks_on()
        axes[i].tick_params(axis="both", which="major", direction="in", labelsize=13, size=4)
        axes[i].tick_params(axis="both", which="minor", direction="in", labelsize=13, size=2)
        axes[i].yaxis.set_major_locator(plt.MaxNLocator(4))

    fig.suptitle(_COVERAGE_TITLE[config.network.analysis_mode], fontsize=22, y=0.98)
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_loss_mode(csv_path, output_path):
    import matplotlib.pyplot as plt
    import pandas as pd

    setup_latex_style()
    df = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(6, 4))
    if "train_loss_epoch" in df.columns:
        # Lightning logged a dedicated per-epoch aggregate; use it directly.
        series = df.dropna(subset=["train_loss_epoch"])
        ax.plot(series["epoch"], series["train_loss_epoch"], color=COLOR_SWYFT, linewidth=1.5, label="Train")
    elif "train_loss" in df.columns:
        # Only the per-step metric is available (logged multiple times per epoch); plotting
        # it raw against the repeated integer epoch column draws vertical streaks, so average
        # it down to one point per epoch first.
        series = df.dropna(subset=["train_loss"]).groupby("epoch")["train_loss"].mean()
        ax.plot(series.index, series.values, color=COLOR_SWYFT, linewidth=1.5, label="Train")
    if "val_loss" in df.columns:
        series = df.dropna(subset=["val_loss"])
        ax.plot(series["epoch"], series["val_loss"], color=COLOR_MCMC, linewidth=1.5, label="Validation")

    ax.set_xlabel("Epoch", fontsize=16, labelpad=10)
    ax.set_ylabel("Loss", fontsize=16, labelpad=10)
    ax.legend(frameon=False, fontsize=14)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.minorticks_on()
    ax.tick_params(axis="both", which="major", direction="in", labelsize=13, size=4)
    ax.tick_params(axis="both", which="minor", direction="in", labelsize=13, size=2)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
