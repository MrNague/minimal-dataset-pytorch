#!/bin/bash
#SBATCH --job-name=test_dataloader
#SBATCH --partition=batch
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/netscratch/%u/test_dataloader_%j.out
#SBATCH --error=/netscratch/%u/test_dataloader_%j.err

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1
python3 -u benchmarks/cluster/check_dataloader.py
