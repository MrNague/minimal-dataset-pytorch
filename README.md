# minimal-dataset-pytorch

**A lightweight experimental PyTorch data-loading library for Parquet-backed image datasets, built and benchmarked during my Bachelor Project at DFKI.**

[![PyPI](https://img.shields.io/pypi/v/minimal-dataset-pytorch.svg)](https://pypi.org/project/minimal-dataset-pytorch/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-supported-ee4c2c.svg)](https://pytorch.org/)

## Why this project?

Deep-learning performance is not only about the GPU. If the input pipeline cannot prepare batches fast enough, expensive compute resources spend time waiting for data.

This project explores a simple question:

> **Can a lightweight data-loading architecture provide competitive throughput while keeping integration with standard PyTorch training code simple?**

The goal was not to replace PyTorch's `DataLoader`, but to design an alternative architecture, measure it carefully, identify bottlenecks, optimize it, and understand where it works well — and where it does not.

## What I built

- Parquet-backed image dataset for PyTorch
- Multi-threaded data-loading pipeline
- Lock-free sample distribution
- Chunked staging between workers and batching
- Single batch orchestrator
- Built-in throughput and queue instrumentation
- Benchmark suite across multiple worker configurations
- PyPI package installable as `minimal-dataset-pytorch`
- External validation on Food-101

## Architecture

```mermaid
flowchart LR
    S[LockFreeSampler] --> W[Worker Threads]
    D[ParquetDataset] --> W
    W --> Q[Chunked Staging Queue]
    Q --> O[Batch Orchestrator]
    O --> B[Batch Queue]
    B --> T[PyTorch Training Loop]
```

The loader keeps the training-loop interface familiar while moving sample loading and batching through a lightweight concurrent pipeline.

## Quick start

```bash
pip install minimal-dataset-pytorch
```

```python
from minimal_dataset import ParquetDataset, DataLoader

dataset = ParquetDataset("images.parquet")

loader = DataLoader(
    dataset,
    batch_size=256,
    num_workers=16,
)

for images, labels in loader:
    # training step
    pass
```

### Loader behaviour (0.2.0)

- `drop_last` defaults to `False`: the final incomplete batch is returned.
- An exception raised by the dataset or `collate_fn` is re-raised in the training loop.
- Each new iteration reshuffles automatically. `set_epoch(seed)` fixes the order of the next one.
- String labels such as `"n01440764"` or `"3"` become an integer tensor; other strings are returned as a list. This is decided per batch, so do not mix both kinds in one dataset.

### Main dependencies

- `torch`
- `torchvision`
- `pyarrow`
- `Pillow`

`ParquetDataset` uses `torchvision.io` for JPEG decoding. Pillow is currently used by `BaseDataset`.

## Benchmark results

### Short epochs, optimized loader

The custom loader was compared with `torch.utils.data.DataLoader` using the same benchmark workload.

These numbers were measured on 0.1.0, before the reliability changes described under "Loader behaviour". They cannot be re-measured: the cluster is no longer available to me.

**Configuration:** 9,984 samples · batch size 256 · 1–32 workers · 3 repetitions per configuration.

| Workers | PyTorch DataLoader | Custom DataLoader |
|---:|---:|---:|
| 1 | 439 samples/s | 454 samples/s |
| 2 | 816 samples/s | 859 samples/s |
| 4 | 1,342 samples/s | 1,536 samples/s |
| 8 | 1,709 samples/s | 2,561 samples/s |
| 16 | 1,388 samples/s | **3,245 samples/s** |
| 32 | 858 samples/s | 3,100 samples/s |

**Peak measured throughput: 3,245 samples/s at 16 workers.**

**This comparison favours the custom loader.** An epoch of 9,984 samples lasts only a few seconds, and the timing includes starting the workers. PyTorch starts one process per worker, while the custom loader starts threads. From 4 to 32 workers, PyTorch takes about 0.25 s longer per worker, which suggests that startup cost explains much of the gap. This was not isolated in a separate measurement.

![PyTorch vs Custom DataLoader](docs/images/parquet/plot_pytorch_vs_ours_current.png)

### Longer epochs, before optimization

An earlier run used the full 100,000-image dataset, with batch size 16 and the loader before its final optimization. There, PyTorch scaled better:

| Workers | PyTorch DataLoader | Custom DataLoader (before optimization) |
|---:|---:|---:|
| 1 | 260 samples/s | 261 samples/s |
| 2 | 525 samples/s | 529 samples/s |
| 4 | 1,020 samples/s | 949 samples/s |
| 8 | 1,719 samples/s | 1,654 samples/s |
| 16 | **2,558 samples/s** | 1,710 samples/s |
| 32 | **2,776 samples/s** | 1,539 samples/s |

![Earlier comparison at batch size 16](docs/images/parquet/plot_comparison_bs16.png)

The optimized loader was not compared with PyTorch on long epochs, so these results do not show which one is faster for a full training run.

### Effect of the optimization

During optimization, peak throughput increased from approximately **1,517 to 3,245 samples/s**.

![Baseline vs Optimized DataLoader](docs/images/comparison/final_scaling.png)

## External validation: Food-101

To test whether the original benchmark result generalized to another workload, I created a separate Food-101 benchmark project.

The result was important: the custom loader remained competitive at low worker counts, but PyTorch scaled better at higher worker counts on this workload.

That result changed the conclusion from **"faster DataLoader"** to a more useful engineering conclusion:

> **Data-loading performance is workload-dependent, and benchmark results should not be generalized without external validation.**

See the companion project: [food101-dataloader-benchmark](https://github.com/MrNague/food101-dataloader-benchmark)

## Current limitations

- Built-in dataset implementations are mainly image-focused
- The Parquet implementation currently loads the table eagerly into memory
- No integrated distributed/DDP sharding
- The current architecture uses one batch orchestrator
- Benchmarking focuses on data-loading throughput rather than full end-to-end training throughput
- The optimized loader has not been compared with PyTorch on long epochs
- The exact cause of the Food-101 high-worker scaling plateau has not yet been fully isolated

The concurrent loader itself can operate on arbitrary dataset samples and supports custom collation, but the provided datasets and default collation path are optimized primarily for images.

## Repository structure

```text
minimal_dataset/   Core library distributed through PyPI
benchmarks/        GPU, storage-format and cluster check scripts
experiments/       Profiling, scaling and optimization experiments
tests/             Automated pytest suite
training/          ResNet-50 baselines, using PyTorch's own DataLoader
scripts/           Environment setup shared by the SLURM launchers
docs/              Architecture documentation and benchmark figures
```

Experimental implementations under `experiments/` are research code and are not part of the public package API. The multiprocessing benchmarks hang on Python 3.14; older versions were not checked.

## Running the scripts

The scripts under `benchmarks/`, `experiments/` and `training/` read their locations from environment variables:

| Variable | Default | Contents |
|---|---|---|
| `MDP_DATA_ROOT` | `data/` | `tiny-imagenet/train/`, `storage_benchmarks/` |
| `MDP_OUTPUT_ROOT` | `outputs/` | CSV files, metrics, checkpoints, some figures |
| `MDP_IMAGENET_DIR` | `$MDP_DATA_ROOT/imagenet` | ImageNet, for `training/` |

`benchmarks/storage/benchmark_parquet.py` creates the `storage_benchmarks/images.parquet` file that most experiments read. Most plotting scripts write to `docs/images/` and must be run from the repository root.

The `.sh` and `.sbatch` launchers target the SLURM cluster used for the project. Submit them from the repository root. `scripts/cluster_env.sh` sets the cluster defaults and activates the virtual environment (`MDP_VENV`); the `#SBATCH --output` lines assume `/netscratch/<user>`. Run `source scripts/cluster_env.sh` before any Python script started by hand on the cluster.

## Project context

**Bachelor Project — DFKI, Kaiserslautern**  
**B.Sc. Computer Science — RPTU Kaiserslautern-Landau**  
**Author:** Pascal Nague  
**Summer Semester 2026**

This repository reflects both the implementation and the performance-engineering process behind the project: design, instrumentation, benchmarking, optimization, external validation, and honest analysis of limitations.
