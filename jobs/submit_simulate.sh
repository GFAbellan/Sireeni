#!/bin/bash
#SBATCH --job-name=darksiren-simulate
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=08:00:00
#SBATCH --output=jobs/logs/simulate_%j.out

# Fill a ZarrStore with simulations, in parallel via joblib (CPU-only, no GPU needed).
#
# Usage:
#   sbatch jobs/submit_simulate.sh [path/to/config.yaml]
# Defaults to configs/default.yaml. simulation.n_jobs in the config should not
# exceed --cpus-per-task above.
#
# Partition is genoa, not rome: the pip-installed numcodecs/zarr in this environment
# crashes with "Illegal instruction" on rome's older AMD EPYC 7H12 (Zen2, no AVX-512).
# genoa's AMD EPYC 9654 and gpu_a100's Intel Xeon both have AVX-512 and work fine.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p jobs/logs

module load 2024
# Batch jobs run a non-interactive shell, so ~/.bashrc's conda-init hook (which normally
# puts this Anaconda3 on PATH) never sources -- add it explicitly.
export PATH="/sw/arch/RHEL9/EB_production/2024/software/Anaconda3/2024.06-1/bin:$PATH"

CONFIG="${1:-configs/default.yaml}"
python3.12 scripts/simulate.py --config "$CONFIG"
