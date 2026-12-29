# Benchmark results

## Short epochs, optimized loader

The custom loader was compared with `torch.utils.data.DataLoader` using the same benchmark workload.

These numbers were measured on 0.1.0, before the reliability changes made in 0.2.0. They cannot be re-measured: the cluster is no longer available to me.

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

![PyTorch vs Custom DataLoader](images/parquet/plot_pytorch_vs_ours_current.png)

## Longer epochs, before optimization

An earlier run used the full 100,000-image dataset, with batch size 16 and the loader before its final optimization. There, PyTorch scaled better:

| Workers | PyTorch DataLoader | Custom DataLoader (before optimization) |
|---:|---:|---:|
| 1 | 260 samples/s | 261 samples/s |
| 2 | 525 samples/s | 529 samples/s |
| 4 | 1,020 samples/s | 949 samples/s |
| 8 | 1,719 samples/s | 1,654 samples/s |
| 16 | **2,558 samples/s** | 1,710 samples/s |
| 32 | **2,776 samples/s** | 1,539 samples/s |

![Earlier comparison at batch size 16](images/parquet/plot_comparison_bs16.png)

The optimized loader was not compared with PyTorch on long epochs, so these results do not show which one is faster for a full training run.

## Effect of the optimization

During optimization, peak throughput increased from approximately **1,517 to 3,245 samples/s**.

![Baseline vs Optimized DataLoader](images/comparison/final_scaling.png)

## Food-101

A separate project, [food101-dataloader-benchmark](https://github.com/MrNague/food101-dataloader-benchmark), repeated the comparison on another workload. The custom loader stayed competitive at low worker counts, but PyTorch scaled better at higher ones. The cause of the custom loader's plateau has not been isolated.
