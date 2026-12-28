#!/bin/bash
#SBATCH --job-name=deep_stages
#SBATCH --partition=A100-80GB
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/netscratch/%u/deep_stages_%j.out
#SBATCH --error=/netscratch/%u/deep_stages_%j.err

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1

for nw in 1 2 4 8 16 32; do
    python3 -u experiments/profiling/benchmark_deep_stages.py --num-workers ${nw}
done

echo "DONE"
