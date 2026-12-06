# Implementation guide

ADEPT combines adaptive subgraph construction, dual-path graph evolution with contrastive learning, and per-user calibrated multi-signal inference.

## Method-to-code map

| Component | Implementation |
|---|---|
| Mean item attributes | `data_utils.load_features`, averaging attribute embeddings |
| Training co-interaction neighbors | `data_utils.cointeraction_users` |
| Coverage-based granularity labels | `gen_adaptive_pseudo_labels.best_k` |
| Bounded granularity prediction | `GranularityController` |
| Normalized interaction and neighbor statistics | `user_stats`, with normalization stored in the controller checkpoint |
| Personalized user retrieval | `slice_rankings` |
| Bipartite subgraph construction | `subgraph_edges` |
| Joint centered SVD initialization | `joint_svd`, using `torch.pca_lowrank` |
| Degree-adaptive reaction strength | `_adaptive_alpha` |
| Dual-path evolution and final-state scoring | `_rdg_evolution`, `forward_subgraph` |
| Diffusion/reaction contrastive views | E(0)+sum(B), E(0)+sum(R) |
| InfoNCE | `info_nce_loss`, using cosine similarity and row blocks |
| Sampled-softmax ranking | `ranking_softmax_loss` |
| Per-user score calibration and fusion | `fuse_scores`, with epsilon 1e-8 |
| Recall/NDCG | `compute_recall_ndcg`, evaluated at 10/20/50 |

## Adaptive subgraph construction

Coverage labels select the smallest retrieval size whose ranked neighbors cover a fraction `THETA` of the user's training co-interaction neighbors. The default threshold is 0.7. The search grid is 50–3000 with step 50 for Netflix and Steam, and 50–800 with step 50 for Amazon-book. The fallback is the maximum retrieval size.

The controller concatenates the user embedding with z-score-normalized interaction and neighbor counts. Its hidden layers are `[256,128]`, with ReLU activations and a bounded sigmoid output. It trains for 50 epochs with Adam at learning rate `3e-4`. Inference rounds the predicted size and selects the corresponding ranked users.

Each personalized graph contains the target user, the retrieved neighbors, and their training interaction edges.

## Dual-path graph evolution

User and item embeddings are initialized by projecting their centered joint feature matrix onto a shared SVD space. At each step, the normalized adjacency produces diffusion B=A E and reaction R=B-A B. The update is:

```text
alpha_i = sigmoid(a + b / sqrt(max(degree_i, 1)))
E_next = E + RDG_DT * (B - E + alpha * R)
```

`RDG_STEPS` sets the number of evolution steps; `RDG_DT` sets the step size. `RDG_T` provides an alternative terminal-time parameterization through `RDG_DT = RDG_T / RDG_STEPS`. Dataset presets specify `RDG_DT` directly.

The final evolution state supplies the scoring embeddings. Contrastive learning aligns the accumulated diffusion and reaction views. InfoNCE sums over nodes, computes user and item losses separately, and averages the two. Row blocks and activation recomputation control memory usage. The LightGCN control uses `GNN_N_LAYERS=2` and averages the initial and propagated embeddings.

## Ranking and fusion

The training objective combines sampled-softmax ranking, weighted contrastive learning and an embedding L2 penalty. The optimizer is AdamW with cosine annealing and degree-aware edge dropout.

Each candidate item receives a structural score, a CF vote count from retrieved neighbors, and a cosine similarity between raw user/item semantic features. Per-user min-max calibration maps each signal to a common scale. The final score is:

```text
score = (1 - beta - gamma) * calibrated_gnn
        + beta * calibrated_cf
        + gamma * calibrated_semantic
```

Evaluation ranks candidate items after excluding training positives. Empty candidate sets contribute zero to the user-averaged metrics. Checkpoint selection uses validation Recall@10; final evaluation loads the selected checkpoint.

## Training configuration

Dataset presets are in `configs/`; shared parameters are in `para.py`.

| Parameter | Default |
|---|---:|
| Ranker learning rate | 1e-3 |
| AdamW weight decay | 1e-2 |
| Cosine minimum learning rate | 1e-5 |
| Ranking examples per batch per process | 256 |
| Maximum sampled negatives | 512 |
| Trailing training positives per user | 8 |
| Ranking temperature | 0.85 |

Negatives are sampled from unseen candidates, with global sampling when the candidate pool is smaller than the requested count. Training positives are excluded from the negative pool. The L2 penalty applies to the target user's and positive item's trainable embeddings.

## Experiment management

All artifacts are stored under `outputs/<dataset>/<EXP_NAME>/`. A run saves `run_config.json`, epoch history, model and optimizer states, scheduler state, per-process RNG states, the selected epoch and final test metrics.

`SEED` controls retriever, controller and SVD initialization. `GNN_SEED` controls ranker training. Distributed training sums gradients across processes and normalizes them by the global number of ranking examples. Checkpoints are written by rank zero.

Resume with `GNN_RESUME=1` using the same experiment name, configuration and process count:

```bash
make gnn-adaptive CONFIG=configs/steam.env GNN_RESUME=1
```

## Ablation controls

| Variant | Make arguments |
|---|---|
| w/o AG | `USE_ADAPTIVE_GRANULARITY=0 FIXED_K_MEAN=1` |
| w/o DualEvo | `USE_DUAL_EVO=0` |
| w/o CL | `RDG_LAMBDA_CL=0` |
| w/o MSF | `GNN_CF_WEIGHT=0 GNN_SEM_WEIGHT=0` |
| w/o CF-Vote | `GNN_CF_WEIGHT=0` |
| w/o Sem | `GNN_SEM_WEIGHT=0` |

The w/o AG control uses a fixed retrieval size equal to the rounded mean of the training pseudo-labels. Generate the mean-sized retrieval sets and train with their graphs:

```bash
make retrieved-mean CONFIG=configs/amazon.env
make graphs CONFIG=configs/amazon.env USE_ADAPTIVE_GRANULARITY=0 FIXED_K_MEAN=1
make gnn CONFIG=configs/amazon.env USE_ADAPTIVE_GRANULARITY=0 FIXED_K_MEAN=1
```

The w/o DualEvo control replaces reaction-diffusion evolution and its contrastive views with standard LightGCN propagation:

```bash
make full-adaptive CONFIG=configs/amazon.env EXP_NAME=without_dualevo USE_DUAL_EVO=0
```

For a specified fixed retrieval size:

```bash
make retrieved-k CONFIG=configs/amazon.env K=100
make graphs CONFIG=configs/amazon.env USE_ADAPTIVE_GRANULARITY=0 TOP_K=100
make gnn CONFIG=configs/amazon.env USE_ADAPTIVE_GRANULARITY=0 TOP_K=100
```

Use separate experiment names to manage different configurations.
