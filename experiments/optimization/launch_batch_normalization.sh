#!/bin/bash

#SBATCH --job-name=batch_norm
#SBATCH --partition=A100-80GB
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/netscratch/%u/batch_norm_%j.out
#SBATCH --error=/netscratch/%u/batch_norm_%j.err

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1

python3 -u experiments/optimization/benchmark_batch_normalization.py
