#!/bin/bash
#SBATCH --job-name=write_lmdb
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/netscratch/%u/write_lmdb.out
#SBATCH --error=/netscratch/%u/write_lmdb.err

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1
python3 benchmarks/storage/write_lmdb.py
