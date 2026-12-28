#!/bin/bash

#SBATCH --job-name=gil_diag
#SBATCH --partition=A100-80GB
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/netscratch/%u/gil_diag_%j.out
#SBATCH --error=/netscratch/%u/gil_diag_%j.err

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1

echo "============================================================"
echo "GIL diagnostic"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURMD_NODENAME"
echo "CPUs: $SLURM_CPUS_PER_TASK"
echo "============================================================"

python3 -u experiments/profiling/benchmark_gil_diagnostic.py \
    --parquet "$MDP_DATA_ROOT/storage_benchmarks/images.parquet" \
    --samples 9984 \
    --output "$MDP_OUTPUT_ROOT/gil_diag_${SLURM_JOB_ID}.csv"

echo "DONE"
