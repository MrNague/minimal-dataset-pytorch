#!/bin/bash
#SBATCH --job-name=resnet50_ddp
#SBATCH --partition=RTXA6000
#SBATCH --gres=gpu:2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=/netscratch/%u/ddp_%j.out
#SBATCH --error=/netscratch/%u/ddp_%j.err

echo "Job started: $(date)"
echo "Node: $(hostname)"

# Submit from the repository root.
cd "${SLURM_SUBMIT_DIR:-$PWD}" || exit 1
source scripts/cluster_env.sh || exit 1

# Lancer avec torchrun (1 processus par GPU)
torchrun --nproc_per_node=2 --nnodes=1 training/train_resnet50_ddp.py

echo "Job ended: $(date)"
