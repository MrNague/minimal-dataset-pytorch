# Running the scripts

The scripts under `benchmarks/`, `experiments/` and `training/` read their locations from environment variables:

| Variable | Default | Contents |
|---|---|---|
| `MDP_DATA_ROOT` | `data/` | `tiny-imagenet/train/`, `storage_benchmarks/` |
| `MDP_OUTPUT_ROOT` | `outputs/` | CSV files, metrics, checkpoints, some figures |
| `MDP_IMAGENET_DIR` | `$MDP_DATA_ROOT/imagenet` | ImageNet, for `training/` |

`benchmarks/storage/benchmark_parquet.py` creates the `storage_benchmarks/images.parquet` file that most experiments read. Most plotting scripts write to `docs/images/` and must be run from the repository root.

The `.sh` and `.sbatch` launchers target the SLURM cluster used for the project. Submit them from the repository root. `scripts/cluster_env.sh` sets the cluster defaults and activates the virtual environment (`MDP_VENV`); the `#SBATCH --output` lines assume `/netscratch/<user>`. Run `source scripts/cluster_env.sh` before any Python script started by hand on the cluster.

The benchmarks in `experiments/multiprocessing/` hang on Python 3.14; older versions were not checked.
