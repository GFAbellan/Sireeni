#!/bin/bash
#SBATCH --job-name=darksiren-fisher
#SBATCH --partition=genoa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --time=02:00:00
#SBATCH --output=jobs/logs/fisher_forecast_%j.out

# Fisher-matrix forecast for the (Ntot, soft_histogram) summary statistic (CPU-only,
# no GPU/store needed -- calls DarkSirenSimulator directly, joblib-parallel over many
# independent simulator calls per parameter point).
#
# Usage:
#   sbatch jobs/submit_fisher_forecast.sh [path/to/config.yaml] [soft_hist|joint2d] [frac_bins] [output.npz]
# Defaults to outputs/nbin200_100k_cosmo_astro/checkpoints/ntot_shape_2/config.yaml, soft_hist, 5,
# and fisher_forecast.py's own default output path. frac_bins is ignored unless stat=joint2d.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p jobs/logs

module load 2024
# Batch jobs run a non-interactive shell, so ~/.bashrc's conda-init hook (which normally
# puts this Anaconda3 on PATH) never sources -- add it explicitly.
export PATH="/sw/arch/RHEL9/EB_production/2024/software/Anaconda3/2024.06-1/bin:$PATH"

CONFIG="${1:-outputs/nbin200_100k_cosmo_astro/checkpoints/ntot_shape_2/config.yaml}"
STAT="${2:-soft_hist}"
FRAC_BINS="${3:-5}"
OUTPUT="${4:-}"
ARGS=(--config "$CONFIG" --n-jobs 72 --stat "$STAT" --frac-bins "$FRAC_BINS")
if [ -n "$OUTPUT" ]; then
    ARGS+=(--output "$OUTPUT")
fi
python3.12 scripts_test/fisher_forecast.py "${ARGS[@]}"
