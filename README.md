![Sireeni logo](sireeni_logo.png)
<sub>*Logo designed by Sofía Franco Oñate*</sub>

[![version](https://img.shields.io/badge/version-0.0.1-blue)](https://github.com/YOUR-USER/sireeni)
[![DOI](https://img.shields.io/badge/DOI-arXiv.2608.04005-brightgreen)](https://arxiv.org/abs/2608.04005)


Sireeni [SI-ree-ni] (Finnish for Siren) is a simulation-based inference (SBI) package to reconstruct cosmological and astrophysical parameters using dark siren catalogs from the Einstein Telescope. It is built on top of the [swyft](https://github.com/undark-lab/swyft) code to perform Marginal Neural Ratio Estimation (MNRE) and the [darksirens](https://gitlab.com/gantinoz/darksirens_hbi/) package for the forward model (mock GW catalog generation).

## Installation

The package requires Python ≥ 3.9. All dependencies (including `swyft==0.4.5` and
`pytorch-lightning==1.9.5`) are declared in `pyproject.toml` and installed automatically.
A GPU is recommended for training but not required.

`darksirens/` (the forward-model package, see below) is included directly in this repo,
so `git clone` brings it along automatically:

```bash
git clone https://github.com/GFAbellan/Sireeni.git
cd Sireeni
pip install -e .
```

## Repository description

- `src/sireeni/` — the package: `simulator.py` (swyft.Simulator forward model),
  `networks.py` (MLP/network architectures), `plotting.py` (corner/loss/coverage plots),
  `store_utils.py` (ZarrStore filled with joblib-parallel), `config.py` (YAML config schema),
  `swyft_patches.py` (patches to swyft to keep custom corner plot settings).
- `scripts/` — main scripts calling the package: `simulate.py`, `train.py`, `plot.py`,
  `generate_mock.py`.
- `scripts_test/` — exploratory scripts (`hparam_search.py`, `fisher_forecast.py`, `plot_soft_histogram_scan.py`,
  `plots_histograms/`).
- `configs/` — YAML configuration files controlling all input parameters (cosmological and
  astrophysical priors, simulation settings, network hyperparameters, analysis mode, etc.).
- `outputs/<run_name>/` — one store per `run_name` (`store/`, `store.sync/`), shared across
  retrainings. Each `scripts/train.py` run gets its own auto-numbered slot:
  `checkpoints/<analysis_mode>_<N>/{*.ckpt, config.yaml}`, `csv_logs/<analysis_mode>_<N>/metrics.csv`,
  `plots_<N>/` (N is one past the highest existing slot for that run + analysis_mode, so retraining
  the same store with different settings never overwrites a previous checkpoint).
- `mock_obs/` — mock observed data used as input to the inference.
- `mcmc/` — MCMC chains for comparison.
- `jobs/` — reference SLURM scripts.
- `darksirens/` — a local copy of [darksirens](https://gitlab.com/gantinoz/darksirens_hbi/),
  the forward model used to generate mock GW catalogs. Included directly in this repo so no
  separate installation is needed.

## Usage

```bash
python scripts/simulate.py --config configs/<your_config>.yaml      # fill a ZarrStore (joblib-parallel)
python scripts/train.py --config configs/<your_config>.yaml         # train a network
python scripts/plot.py \
    --config outputs/<run_name>/checkpoints/<analysis_mode>_<N>/config.yaml \
    --mode corner    # corner | loss | coverage
```

`simulate.py`/`train.py`'s `--config` points to a YAML file in `configs/` that controls all
input parameters (priors, simulation settings, network hyperparameters, analysis mode, etc.).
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

## SLURM jobs (for HPC clusters)

Reference submission scripts are provided in `jobs/`:

```bash
sbatch jobs/submit_simulate.sh configs/<your_config>.yaml   # many-CPU, no GPU
sbatch jobs/submit_train.sh configs/<your_config>.yaml      # 1 GPU
```

You will likely need to adapt the `#SBATCH` headers and module/environment setup to your cluster.

## Credit

If you use the Sireeni package in your work, please cite the paper:

```bibtex
@article{Antinozzi:2026hiz,
    author = "Antinozzi, Giovanni and Franco Abell{\'a}n, Guillermo and Sciotti, Davide and Martinelli, Matteo",
    title = "{Cosmology in the Einstein Telescope era: comparing traditional and simulation-based methods for population inference}",
    eprint = "2608.04005",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.CO",
    month = "8",
    year = "2026"
}
```

Any questions or comments may be directed to g.francoabellan@gmail.com
