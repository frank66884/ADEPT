# ADEPT: Adaptive Dual-Path Evolution with Per-User Tuning for Graph-Based Recommendation

[简体中文](README.zh-CN.md)

ADEPT combines learned subgraph granularity, dual-path reaction-diffusion graph evolution with contrastive supervision, and per-user calibrated structural, collaborative and semantic scores. Fusion weights are shared across users and selected on validation data.

See the [implementation guide](docs/REPRODUCIBILITY.md) for method details, hyperparameters and experiment management.

## Installation

Use Python 3.10 or newer. Install a PyTorch 2.1+ wheel for your CPU/CUDA platform, then:

```bash
make install
```

The tested environment uses Python 3.10, PyTorch 2.6 and PyG 2.7. See [testing](docs/VALIDATION.md) for dependency versions and test commands.

## Data

The datasets are sourced from [LLMRec](https://github.com/HKUDS/LLMRec) and [RLMRec](https://github.com/HKUDS/RLMRec).

## Run

```bash
make setup
# Edit DATA_DIR, OUTPUT_DIR and CUDA_VISIBLE_DEVICES in .env as needed.
make full-adaptive CONFIG=configs/amazon.env
make eval CONFIG=configs/amazon.env
```

Choose `configs/netflix.env`, `configs/steam.env` or `configs/amazon.env`. Settings can be overridden with Make arguments. Configuration precedence is **Make arguments > exported environment > dataset preset > .env > defaults**.

`full-adaptive` runs the complete training pipeline. Individual stages are also available:

| Target | Action |
|---|---|
| `check-data` | Check input files |
| `train` | Train the retriever and export user rankings |
| `adaptive-labels` | Generate coverage labels |
| `adaptive-controller` | Train the granularity controller |
| `adaptive-retrieved` | Predict personalized retrieval sizes |
| `graphs-adaptive` | Construct personalized graphs |
| `gnn-adaptive` | Train the ranker and evaluate the selected checkpoint |
| `eval` | Evaluate a saved checkpoint |
| `retrieved-mean` | Build fixed-size retrieval using the mean training granularity |

For example, `make gnn-adaptive CONFIG=configs/steam.env` runs the ranker stage. Use `make help` to list targets.

Multi-GPU training and resume:

```bash
make train-ddp CONFIG=configs/steam.env NPROC=2 CUDA_VISIBLE_DEVICES=0,1
make gnn-adaptive-ddp CONFIG=configs/steam.env NPROC=2 CUDA_VISIBLE_DEVICES=0,1
make gnn-adaptive CONFIG=configs/steam.env GNN_RESUME=1
```

Outputs are stored under `outputs/<dataset>/<EXP_NAME>/`. Set `EXP_NAME` for separate runs, `SEED` for retriever/controller/SVD initialization and `GNN_SEED` for ranker training. Experiment settings are described in the [implementation guide](docs/REPRODUCIBILITY.md).

## Experimental settings

| Parameter | Netflix | Steam | Amazon-book |
|---|---:|---:|---:|
| Embedding dimension | 128 | 384 | 384 |
| Evolution steps | 4 | 4 | 4 |
| Euler step `RDG_DT` | 0.5 | 2.0 | 2.0 |
| Contrastive weight | 1.0 | 1.0 | 1.0 |
| Contrastive temperature | 0.2 | 0.1 | 0.1 |
| L2 coefficient | 1e-5 | 1e-5 | 1e-5 |
| CF weight β | 0.03 | 0.02 | 0.17 |
| Semantic weight γ | 0.04 | 0.06 | 0.13 |
| Maximum epochs | 60 | 200 | 200 |
| Early-stop patience | 5 | 5 | 5 |
| Edge dropout | 0.6 | 0.6 | 0.6 |

`RDG_DT` sets the Euler step size. All three presets use four evolution steps and coverage threshold `THETA=0.7`. The six ablation configurations are listed in the [implementation guide](docs/REPRODUCIBILITY.md#ablation-controls).

## Optional LLM feature generation

GPT-4o-mini generates user profiles from training interactions, and `text-embedding-ada-002` encodes profiles and item attributes. The Netflix profile prompt follows Appendix A.

```bash
# Preview the inputs and an example prompt:
make augment CONFIG=configs/netflix.env ARGS="--dry-run"
# Set OPENAI_API_KEY in .env, then generate features:
make augment CONFIG=configs/netflix.env
# For other domains, use ARGS="--domain games" or ARGS="--domain books".
```

Profile generation resumes from saved responses and reuses existing embedding files.

## Testing

```bash
make check                              # formula and regression tests
make smoke                              # synthetic CPU run, including resume and fixed-k control
make smoke-ddp                          # two-process synthetic CPU run
```

## Code map

| File | Responsibility |
|---|---|
| `main.py`, `model.py` | Neural user retriever and full ranking export |
| `gen_adaptive_pseudo_labels.py` | Coverage labels from all training co-interaction users |
| `granularity_controller.py`, `train_granularity_controller.py` | User features, normalized training statistics and granularity MLP |
| `build_retrieved_adaptive.py`, `construct_graph.py` | Controller inference and personalized bipartite graphs |
| `gnn.py`, `eval_compare.py` | Joint SVD, evolution, losses, calibrated fusion and evaluation |
| `data_utils.py`, `runtime.py`, `para.py` | Data contract, distributed execution and configuration |
| `configs/`, `scripts/`, `tests/` | Dataset presets, checks and numerical verification |

Released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for acknowledgments and [CITATION.cff](CITATION.cff) for citation information.
