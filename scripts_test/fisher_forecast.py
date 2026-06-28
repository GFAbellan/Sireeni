#!/usr/bin/env python
"""Fisher-matrix forecast for the (Ntot, soft_histogram) summary statistic.

Tests whether the broad Omega_m/H0 posteriors seen in trained ntot_shape corner plots
are a real degeneracy of the forward model + summary statistic, or an artifact of network
architecture / training-simulation budget. Computes finite-difference derivatives of the
coarsened soft-histogram (+ Ntot) data vector w.r.t. all inferred parameters directly from
DarkSirenSimulator (no swyft training involved), Monte-Carlo estimates the data-vector
covariance at the fiducial point, builds the Fisher matrix F = J^T Cov^-1 J, then compares:
  - sigma(Omega_m), sigma(H0) marginalized over the astro nuisance params (inv(F) diagonal)
  - sigma(Omega_m), sigma(H0) if astro params were perfectly known (inv(F[:2,:2]) diagonal)
A big marginalized/fixed ratio means the degeneracy is physical, not a training artifact.

Each simulator call takes ~10-20s (compute_GWmock), so this is meant to run as a SLURM job
(see jobs/submit_fisher_forecast.sh) with many CPUs, not interactively.

This is a one-off test script, not part of the dark_siren_sbi package -- everything it needs
(prior_widths/simulate_many/etc., formerly src/dark_siren_sbi/fisher.py) lives in this file.

Usage:
    python scripts_test/fisher_forecast.py --config outputs/.../checkpoints/ntot_shape_2/config.yaml \\
        --n-reps-fid 1000 --n-reps-deriv 500 --n-jobs 72
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from dark_siren_sbi import paths
from dark_siren_sbi.config import RunConfig, inferred_param_names, load_config, param_bounds, param_fiducial
from dark_siren_sbi.simulator import DarkSirenSimulator

N_COSMO = 2  # theta = [omega_m, h0, <inferred astro params...>], cosmo always first


def prior_widths(config: RunConfig) -> np.ndarray:
    bounds = param_bounds(config)
    return bounds[:, 1] - bounds[:, 0]


def _one_draw(config: RunConfig, theta: np.ndarray, coarsen: int) -> np.ndarray:
    # Fresh DarkSirenSimulator per call: it caches dL/sigma_dL as mutable instance
    # state during get_histogram(), so sharing one instance across joblib workers
    # would race (same reason store_utils.fill_store_parallel does this).
    simulator = DarkSirenSimulator(config)
    z = theta[:N_COSMO]
    astro = theta[N_COSMO:] if theta.size > N_COSMO else None
    fine_hist = simulator.get_histogram(z, astro)
    soft = simulator.get_soft_histogram(z)
    ntot = float(fine_hist.sum())

    n_bins = soft.shape[0]
    if n_bins % coarsen != 0:
        raise ValueError(f"histogram.n_bins={n_bins} not divisible by coarsen={coarsen}")
    coarse = soft.reshape(n_bins // coarsen, coarsen).sum(axis=1)
    return np.concatenate([coarse, [ntot]])


def simulate_many(config: RunConfig, theta: np.ndarray, n_reps: int, n_jobs: int, coarsen: int) -> np.ndarray:
    rows = Parallel(n_jobs=n_jobs)(delayed(_one_draw)(config, theta, coarsen) for _ in range(n_reps))
    return np.stack(rows)


def mean_and_covariance(samples: np.ndarray):
    return samples.mean(axis=0), np.cov(samples, rowvar=False)


def active_mask(cov: np.ndarray, rel_tol: float = 1e-6) -> np.ndarray:
    """Data-vector entries with ~0 variance (e.g. coarse dL bins outside the catalog's
    support) carry no information and would make cov singular -- drop them."""
    var = np.diag(cov)
    return var > rel_tol * var.max()


def fisher_matrix(jacobian: np.ndarray, cov: np.ndarray, mask: np.ndarray) -> np.ndarray:
    cov_m = cov[np.ix_(mask, mask)]
    jac_m = jacobian[mask, :]
    cov_inv = np.linalg.pinv(cov_m, rcond=1e-10)
    return jac_m.T @ cov_inv @ jac_m


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--n-reps-fid", type=int, default=1000, help="MC reps to estimate the fiducial covariance")
    parser.add_argument("--n-reps-deriv", type=int, default=500, help="MC reps per +/- finite-difference point")
    parser.add_argument("--n-jobs", type=int, default=70)
    parser.add_argument(
        "--step-frac", type=float, default=0.05, help="Finite-difference step, as a fraction of each parameter's prior width"
    )
    parser.add_argument(
        "--coarsen", type=int, default=8, help="Sum this many adjacent fine soft-histogram bins into one coarse bin"
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    param_names = inferred_param_names(config)
    theta_fid = param_fiducial(config)
    widths = prior_widths(config)
    steps = args.step_frac * widths

    output = args.output or (paths.run_dir(config.run_name) / "fisher" / "forecast.npz")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Parameters: {param_names}")
    print(f"Fiducial theta: {theta_fid}")
    print(f"Prior widths: {widths}")
    print(f"Finite-difference steps ({args.step_frac:.0%} of width): {steps}")

    print(f"\nRunning {args.n_reps_fid} fiducial reps for the covariance estimate...")
    fid_samples = simulate_many(config, theta_fid, args.n_reps_fid, args.n_jobs, args.coarsen)
    mean0, cov0 = mean_and_covariance(fid_samples)
    mask = active_mask(cov0)
    print(f"{mask.sum()} / {len(mask)} data-vector entries have non-negligible variance and are kept")

    jac_cols = []
    for i, name in enumerate(param_names):
        theta_plus, theta_minus = theta_fid.copy(), theta_fid.copy()
        theta_plus[i] += steps[i]
        theta_minus[i] -= steps[i]
        print(f"\nRunning {2 * args.n_reps_deriv} derivative reps for {name} (+/- {steps[i]:.4g})...")
        samp_plus = simulate_many(config, theta_plus, args.n_reps_deriv, args.n_jobs, args.coarsen)
        samp_minus = simulate_many(config, theta_minus, args.n_reps_deriv, args.n_jobs, args.coarsen)
        deriv = (samp_plus.mean(axis=0) - samp_minus.mean(axis=0)) / (2 * steps[i])
        jac_cols.append(deriv)
    jacobian = np.stack(jac_cols, axis=1)  # (n_data, n_params)

    fisher = fisher_matrix(jacobian, cov0, mask)

    np.savez(
        output,
        param_names=param_names,
        theta_fid=theta_fid,
        widths=widths,
        steps=steps,
        mean0=mean0,
        cov0=cov0,
        mask=mask,
        jacobian=jacobian,
        fisher=fisher,
    )
    print(f"\nSaved {output}")

    # --- human-readable summary -------------------------------------------------
    cov_full = np.linalg.inv(fisher)
    sigma_marg = np.sqrt(np.diag(cov_full))
    cov_cosmo_fixed = np.linalg.inv(fisher[:2, :2])
    sigma_fixed = np.sqrt(np.diag(cov_cosmo_fixed))

    print("\n=== Marginalized (astro free) vs astro-fixed 1-sigma forecast ===")
    for i, name in enumerate(param_names[:2]):
        print(
            f"{name}: sigma_marginalized={sigma_marg[i]:.4g}  sigma_astro_fixed={sigma_fixed[i]:.4g}  "
            f"degradation={sigma_marg[i] / sigma_fixed[i]:.2f}x"
        )

    corr = cov_full / np.outer(sigma_marg, sigma_marg)
    print("\nCorrelation matrix (astro marginalized), rows/cols = " + ", ".join(param_names))
    print(np.round(corr, 3))

    if len(param_names) > 2:
        print("\n=== Fixing one astro param at a time (others still free) ===")
        for j, name in enumerate(param_names[2:], start=2):
            keep = [0, 1] + [k for k in range(2, len(param_names)) if k != j]
            cov_sub = np.linalg.inv(fisher[np.ix_(keep, keep)])
            print(f"Fixing {name}: sigma(omega_m)={np.sqrt(cov_sub[0, 0]):.4g}  sigma(h0)={np.sqrt(cov_sub[1, 1]):.4g}")

    eigvals, eigvecs = np.linalg.eigh(np.diag(widths) @ fisher @ np.diag(widths))
    order = np.argsort(eigvals)
    print("\n=== Width-normalized Fisher eigenvalues (smallest = least-constrained combination) ===")
    for k in order:
        terms = ", ".join(f"{c:+.2f}*{n}" for c, n in zip(eigvecs[:, k], param_names))
        print(f"eigval={eigvals[k]:.4g}:  {terms}")


if __name__ == "__main__":
    main()
