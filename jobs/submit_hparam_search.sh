#!/bin/bash
#SBATCH --job-name=darksiren-hparam
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=24:00:00
#SBATCH --output=jobs/logs/hparam_search_%j.out

# Optuna hyperparameter search against an existing filled ZarrStore (1 GPU).
#
# Usage:
#   sbatch jobs/submit_hparam_search.sh [path/to/config.yaml] [n_trials]
# Defaults to configs/nbin200_100k_cosmo_astro.yaml and 30 trials.
# Resumable: rerunning with the same config continues the same Optuna study
# (sqlite storage lives under outputs/<run_name>_optuna/study.db).

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p jobs/logs

module load 2024
# Batch jobs run a non-interactive shell, so ~/.bashrc's conda-init hook (which normally
# puts this Anaconda3 on PATH) never sources -- add it explicitly.
export PATH="/sw/arch/RHEL9/EB_production/2024/software/Anaconda3/2024.06-1/bin:$PATH"

CONFIG="${1:-configs/nbin200_100k_cosmo_astro.yaml}"
N_TRIALS="${2:-30}"
python3.12 scripts_test/hparam_search.py --config "$CONFIG" --n-trials "$N_TRIALS" "${@:3}"
