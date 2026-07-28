# dark-siren-sbi

Simulation-based inference (SBI) pipeline to reconstruct cosmological and astrophysical parameters from Einstein Telescope dark-siren catalogs. It relies on [swyft](https://github.com/undark-lab/swyft) to perform marginal neural ratio
estimation and the [darksirens](https://gitlab.com/gantinoz/darksirens_hbi/) package for the forward model (mock GW catalog generation).

## Install

Requires Python ≥ 3.9. All dependencies (including the pinned `swyft==0.4.5` and
`pytorch-lightning==1.9.5`) are declared in `pyproject.toml` and installed automatically.
A CUDA-capable GPU is recommended for training but not required.

`darksirens/` (the forward-model package, see below) is included directly in this repo,
so `git clone` brings it along automatically — no separate setup step:

```bash
git clone https://github.com/GFAbellan/SBI_darksirens.git
cd SBI_darksirens
pip install -e .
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
- `mock_obs/`, `mcmc/`, `plots/` — shared fixtures and comparison MCMC chains.
- `jobs/` — reference SLURM scripts.
- `darksirens/` — a local copy of [darksirens](https://gitlab.com/gantinoz/darksirens_hbi/),
  the forward model used to generate mock GW catalogs. Included directly in this repo so no
  separate installation is needed. Contains local patches for scipy 1.14+ compatibility on top
  of the original code.

## Running

```bash
python scripts/simulate.py --config configs/default.yaml      # fill a ZarrStore (joblib-parallel)
python scripts/train.py --config configs/default.yaml         # train a network
python scripts/plot.py \
    --config outputs/<run_name>/checkpoints/<analysis_mode>_<N>/config.yaml \
    --mode corner    # corner | loss | coverage
```

`simulate.py`/`train.py`'s `--config` controls the run via the shared YAML schema (cosmo/astro
priors, darksirens specs, mock-observation source, histogram bins, simulation count, training
hyperparameters, analysis mode) — see `configs/default.yaml` for all fields and their defaults.
`plot.py`'s `--config` must instead point at the config.yaml copy inside a specific
`checkpoints/<analysis_mode>_<N>/` slot (printed by `train.py` when it finishes), since the
checkpoint, csv log, and output plot for that training run are all resolved from that same slot.

### Example: reproduce the plots

If you already have a trained run (e.g. `outputs/100k_cosmo_only/`), you can go straight to
plotting without re-simulating or re-training:

```bash
python scripts/plot.py --config outputs/100k_cosmo_only/checkpoints/ntot_1/config.yaml --mode corner
python scripts/plot.py --config outputs/100k_cosmo_only/checkpoints/ntot_shape_1/config.yaml --mode corner
python scripts/plot.py --config outputs/100k_cosmo_only/checkpoints/ntot_shape_1/config.yaml --mode coverage
```

## SLURM jobs (HPC clusters)

Reference submission scripts are provided in `jobs/`:

```bash
sbatch jobs/submit_simulate.sh configs/default.yaml   # many-CPU, no GPU
sbatch jobs/submit_train.sh configs/default.yaml      # 1 GPU
```

Both default to `configs/default.yaml` if no argument is given, and write logs to `logs/`.
You will likely need to adapt the `#SBATCH` headers and module/environment setup to your cluster.
