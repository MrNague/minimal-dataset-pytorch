# minimal-dataset-pytorch

[![PyPI](https://img.shields.io/pypi/v/minimal-dataset-pytorch.svg)](https://pypi.org/project/minimal-dataset-pytorch/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

An experimental multi-threaded data loader for PyTorch, with a Parquet-backed image dataset. I built and benchmarked it for my Bachelor Project at DFKI, to find out where a lightweight loader can compete with PyTorch's `DataLoader` and where it cannot.

## Quick start

```bash
pip install minimal-dataset-pytorch
```

```python
from minimal_dataset import ParquetDataset, DataLoader

# Parquet file with an "image" column (JPEG bytes) and a "label" column
dataset = ParquetDataset("images.parquet")
loader = DataLoader(dataset, batch_size=256, num_workers=16)

for images, labels in loader:
    ...  # training step
```

Since version 0.2.0:

- The final incomplete batch is returned, unless `drop_last=True`.
- Errors from the dataset or `collate_fn` are raised in the training loop.
- Every epoch is reshuffled. `set_epoch(seed)` fixes the order of the next one.
- Labels such as `"n01440764"` or `"3"` become integers; other strings are returned as a list. Do not mix both kinds in one dataset.

## How it works

Sampler → worker threads → staging queue → batch orchestrator → batch queue → training loop

Each worker thread owns its share of the samples and passes them on in chunks, which reduces contention between threads. Built-in metrics record throughput and queue waits. See the [pipeline diagram and figures](https://github.com/MrNague/minimal-dataset-pytorch/blob/main/docs/architecture.md).

## Results

Optimization raised peak throughput from about **1,517 to 3,245 samples/s** at 16 workers. These figures predate the 0.2.0 fixes.

![Baseline and optimized loader throughput by number of workers](https://raw.githubusercontent.com/MrNague/minimal-dataset-pytorch/main/docs/images/comparison/final_scaling.png)

Compared with PyTorch's `DataLoader`, the result depends on the workload:

| Workload | Custom loader | PyTorch |
|---|---:|---:|
| 9,984 images, batch size 256, 16 workers, optimized loader | **3,245 samples/s** | 1,388 samples/s |
| 100,000 images, batch size 16, 16 workers, before optimization | 1,710 samples/s | **2,558 samples/s** |

The first row favours the custom loader: the epoch is short and the timing includes starting PyTorch's worker processes. The optimized loader was never compared with PyTorch on long epochs. In a [separate Food-101 benchmark](https://github.com/MrNague/food101-dataloader-benchmark), PyTorch also scaled better at high worker counts.

See the [full results and method](https://github.com/MrNague/minimal-dataset-pytorch/blob/main/docs/benchmarks.md).

## Limitations

- The whole Parquet table is loaded into memory.
- There is no DDP sharding.
- The included datasets and default collation target images.
- Benchmarks measure data loading, not full training.

## Repository

| Folder | Contents |
|---|---|
| `minimal_dataset/` | The library published on PyPI |
| `tests/` | Automated tests |
| `benchmarks/`, `experiments/` | Research code, see [how to run it](https://github.com/MrNague/minimal-dataset-pytorch/blob/main/docs/running-scripts.md) |
| `training/` | ResNet-50 baselines, using PyTorch's own `DataLoader` |
| `docs/` | Results, figures and architecture |

---

Pascal Nague · Bachelor Project, DFKI Kaiserslautern · B.Sc. Computer Science, RPTU Kaiserslautern-Landau · Summer Semester 2026

Code license: [MIT](https://github.com/MrNague/minimal-dataset-pytorch/blob/main/LICENSE)
