# Testing

## Tested environment

| Component | Version |
|---|---|
| Python | 3.10.19 |
| PyTorch | 2.6.0+cu124 |
| PyTorch Geometric | 2.7.0 |
| NumPy | 1.26.4 |
| SciPy | 1.15.3 |
| pandas | 2.3.3 |
| tqdm | 4.67.1 |
| requests | 2.32.5 |

## Test commands

```bash
make check
make smoke
make smoke-ddp
```

| Check | Result |
|---|---|
| Formula and regression tests | 28 tests passed |
| Single-process synthetic CPU pipeline | 28 stages passed |
| Two-process synthetic CPU pipeline | 29 stages passed |
| Distributed gradient reference | Gradients and SGD updates match the analytic global-batch reference |
| Checkpoint resume | Passed with one and two processes |
| Fixed-k and mean-granularity retrieval | Passed |
| Six ablation configurations | Passed |
| Dataset presets against Appendix B | Passed |
| Clean source directory with Makefile and 1536-dimensional features | Passed |
| Python compilation, shell syntax and whitespace checks | Passed |

The numerical tests cover centered joint SVD, Euler evolution and accumulated views against a dense adjacency reference, adaptive-parameter gradients, block InfoNCE values and gradients, sampled softmax, signal calibration, coverage labels, controller bounds, global item IDs, zero-degree targets, negative sampling, multi-positive metrics, LightGCN layer aggregation, attribute averaging, checkpoint loading and Make argument precedence.

The pipeline tests use temporary synthetic inputs and exercise retriever training, ranking export, coverage labeling, controller training and inference, graph construction, ranker training, independent evaluation, checkpoint resume, fixed-k retrieval and all six ablation controls. Evaluation retains all 12 fixture users. Regression tests also verify that empty candidate sets remain in the metric denominator. The distributed test checks a batch in which one process has no examples.
