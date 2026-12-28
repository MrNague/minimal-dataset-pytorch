#!/bin/bash
#SBATCH --job-name=bench_parquet
#SBATCH --partition=batch
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/netscratch/%u/parquet_%j.out
#SBATCH --error=/netscratch/%u/parquet_%j.err

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1
python3 benchmarks/storage/benchmark_parquet.py
