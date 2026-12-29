#!/bin/bash
# Full DataLoader benchmark sweep on A100 CPU nodes
#SBATCH --job-name=dl_full_bench
#SBATCH --partition=A100-80GB
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/netscratch/%u/dl_full_bench.out
#SBATCH --error=/netscratch/%u/dl_full_bench.err

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1

BATCH_SIZES=(16 32 64 128 256 512 1024 2048 4096)
NUM_WORKERS=(1 2 4 8 16 32)

echo "batch_size,num_workers,batches,time_s,throughput,worker_util,staging_empty,staging_full,batch_wait_s,mem_gb"

for bs in "${BATCH_SIZES[@]}"; do
    for nw in "${NUM_WORKERS[@]}"; do
        python3 -u experiments/scaling/benchmark_dataloader.py \
            --batch-size ${bs} --num-workers ${nw}
    done
done

echo "DONE"

