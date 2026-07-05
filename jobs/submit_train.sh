#!/bin/bash
#SBATCH --job-name=darksiren-train
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=08:00:00
#SBATCH --output=jobs/logs/train_%j.out

# Train a DarkSirenNetwork against a filled ZarrStore (1 GPU).
#
# Usage:
#   sbatch jobs/submit_train.sh [path/to/config.yaml]
# Defaults to configs/default.yaml. Run jobs/submit_simulate.sh first so the
# store referenced by the config is already filled.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p jobs/logs

module load 2024
# Batch jobs run a non-interactive shell, so ~/.bashrc's conda-init hook (which normally
# puts this Anaconda3 on PATH) never sources -- add it explicitly.
export PATH="/sw/arch/RHEL9/EB_production/2024/software/Anaconda3/2024.06-1/bin:$PATH"

CONFIG="${1:-configs/default.yaml}"
python3.12 scripts/train.py --config "$CONFIG" "${@:2}"
