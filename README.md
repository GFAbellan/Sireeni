# dark-siren-sbi

Simulation-based inference (SBI) of H0/Omega_m from Einstein Telescope dark-siren catalogs,
using [swyft](https://github.com/undark-lab/swyft) for truncated marginal neural ratio
estimation and the vendored [darksirens](https://gitlab.com/matmartinelli/darksirens) package
for the forward model (mock GW catalog generation).

## Install

On this cluster, `swyft==0.4.5` + `pytorch-lightning==1.9.5` + CUDA-enabled `torch` are only
known to work together under the `2024` software stack's `python3.12` (`module load 2024`).
Other `python3`/`pip` on `$PATH` (e.g. `~/.local`'s default python3.7) resolve to unrelated,
older swyft dev-branch installs — always invoke `python3.12` explicitly after `module load 2024`,
not bare `python`/`python3`.

`darksirens/` (the vendored forward-model package, see below) is tracked directly in this repo,
so `git clone` brings it along automatically — no separate setup step:

```bash
module load 2024
python3.12 -m pip install -e .
```

## Repository layout

- `src/dark_siren_sbi/` — the package: `simulator.py` (swyft.Simulator forward model),
  `networks.py` (MLP/network architectures), `plotting.py` (corner/loss/coverage plots),
  `store_utils.py` (joblib-parallel ZarrStore filling), `config.py` (YAML config schema),
  `swyft_patches.py` (monkeypatch preserving the hand-edited 2-contour-level corner plots).
- `scripts/` — thin CLIs calling into the package: `simulate.py`, `train.py`, `plot.py`,
  `generate_mock.py`.
- `scripts_test/` — one-off / exploratory scripts, not part of the package or its supported
  CLI surface (`hparam_search.py`, `fisher_forecast.py`, `plot_soft_histogram_scan.py`,
  `plots_histograms/`).
- `configs/default.yaml` — shared config schema, pre-filled with Optuna-tuned hyperparameters.
- `outputs/<run_name>/` — one store per `run_name` (`store/`, `store.sync/`), shared across
  retrainings. Each `scripts/train.py` run gets its own auto-numbered slot:
  `checkpoints/<analysis_mode>_<N>/{*.ckpt, config.yaml}`, `csv_logs/<analysis_mode>_<N>/metrics.csv`,
  `plots_<N>/` (N is one past the highest existing slot for that run + analysis_mode, so retraining
  the same store with different settings never overwrites a previous checkpoint).
  `outputs/nbin200_example_run/` ships a working pre-trained example (see below).
- `mock_obs/`, `mcmc/`, `plots/` — shared fixtures and comparison MCMC chains.
- `notebooks/` — the original notebook this repo was restructured from, kept for reference only.
- `jobs/` — reference SLURM scripts.
- `darksirens/` — the vendored forward-model package, originally from
  https://gitlab.com/matmartinelli/darksirens.git, flattened so the package source sits directly
  at `darksirens/` (not `darksirens/darksirens/`, which is how it ships upstream) and tracked
  directly in this repo (its own git history was dropped) so it transfers as plain files via
  `git clone`. Carries local scipy 1.14+ compatibility patches on top of upstream — diff against
  a fresh clone of the gitlab repo to see them. Installed as a normal package by this repo's own
  `pip install -e .` — not a separate step.

## Running

```bash
module load 2024
python3.12 scripts/simulate.py --config configs/default.yaml      # fill a ZarrStore (joblib-parallel)
python3.12 scripts/train.py --config configs/default.yaml         # train a network
python3.12 scripts/plot.py \
    --config outputs/<run_name>/checkpoints/<analysis_mode>_<N>/config.yaml \
    --mode corner    # corner | loss | coverage
```

`simulate.py`/`train.py`'s `--config` controls the run via the shared YAML schema (cosmo/astro
priors, darksirens specs, mock-observation source, histogram bins, simulation count, training
hyperparameters, analysis mode) — see `configs/default.yaml` for all fields and their defaults.
`plot.py`'s `--config` must instead point at the config.yaml copy inside a specific
`checkpoints/<analysis_mode>_<N>/` slot (printed by `train.py` when it finishes), since the
checkpoint, csv log, and output plot for that training run are all resolved from that same slot.

### Try the bundled example

`outputs/nbin200_example_run/` already has a filled store and trained checkpoints for both
supported analysis modes (`ntot`, `ntot_shape`), so plotting works without simulating or
training first:

```bash
python3.12 scripts/plot.py --config outputs/nbin200_example_run/config.yaml --mode corner
python3.12 scripts/plot.py --config outputs/nbin200_example_run/config_ntot.yaml --mode corner
python3.12 scripts/plot.py --config outputs/nbin200_example_run/config_ntot.yaml --mode coverage
```

(`config.yaml`/`config_ntot.yaml` describe the same store under the two
different network architectures the example checkpoints were actually trained with — they are
not interchangeable.)

## SLURM jobs

```bash
sbatch jobs/submit_simulate.sh configs/default.yaml   # many-CPU, no GPU
sbatch jobs/submit_train.sh configs/default.yaml      # 1 GPU
```

Both default to `configs/default.yaml` if no argument is given, and write logs to `logs/`.

Batch jobs run a non-interactive shell, so `~/.bashrc`'s conda-init hook (which normally puts
the `2024`-stack Anaconda3 on `PATH` for interactive sessions) never sources; both scripts add
that `PATH` entry explicitly after `module load 2024` rather than relying on it.
