# ADEPT: Adaptive Dual-Path Evolution with Per-User Tuning for Graph-Based Recommendation

Xiaolong Luo, Bo Liu, Zihao Huang, Shichao Zhang, Jingqi Ye, and Fujun Han

[arXiv](https://arxiv.org/abs/2612.09496) · [PDF](https://arxiv.org/pdf/2612.09496) · [Quick Start](#quick-start) · [Datasets](#datasets) · [Citation](#citation)

## News

- Our paper has been accepted at **AAAI 2027** 🎉

## Introduction

A fixed neighborhood can introduce noise for active users and miss useful neighbors for users with sparse histories. **ADEPT** uses the interaction graph and LLM embeddings to learn how many neighbors to retrieve for each user and rank unseen items in the resulting subgraph.

1. **Adaptive Granularity (AG)** predicts neighborhood size from a user's profile and interaction statistics. For supervision, we find the smallest neighborhood that covers a target fraction of users who share an item with the target user.
2. **Dual-Path Graph Evolution with Contrastive Learning (DualEvo/CL)** combines diffusion for shared preferences with a degree-dependent reaction term for individual differences. A contrastive loss aligns the two views.
3. **Per-User Calibrated Multi-Signal Inference (MSF)** applies min–max normalization to graph scores, neighbor votes, and semantic similarities over each user's candidates. The fusion weights are shared across users.

## Repository Structure

This repository provides the core ADEPT implementation. Prepare semantic embeddings and full user rankings separately.

| File | Purpose |
| --- | --- |
| [`data_utils.py`](data_utils.py) | Prepare features and interactions, compute user statistics, and validate rankings. |
| [`granularity_controller.py`](granularity_controller.py) | Generate coverage labels and train the neighborhood size predictor. |
| [`construct_graph.py`](construct_graph.py) | Select neighbors and construct personalized user–item subgraphs. |
| [`gnn.py`](gnn.py) | Implement dual-path evolution, training losses, score fusion, Recall, and NDCG. |

## Quick Start

### 1. Set up the environment

The example below runs on CPU with Python 3.11, NumPy, SciPy, and PyTorch.

```bash
git clone https://github.com/frank66884/ADEPT.git
cd ADEPT
python -m pip install -r requirements-min.txt
```

### 2. Prepare the inputs

Use zero-based IDs aligned across all inputs. Let `U` and `I` denote the numbers of users and items, and `D` the embedding dimension.

| Input | Format |
| --- | --- |
| Training interactions | A SciPy sparse matrix of shape `(U, I)`. Each positive entry represents an observed interaction. |
| User features | A NumPy array of shape `(U, D)` containing user profile embeddings. |
| Item features | A NumPy array of shape `(I, D)` or a dictionary mapping each attribute to an array of that shape. ADEPT averages the attribute embeddings. |
| User rankings | A dictionary mapping each user ID to all `U - 1` other user IDs, ordered from most to least relevant. |

The [CORONA retriever](https://github.com/BUPT-GAMMA/CORONA/blob/main/model.py) returns a selected set of neighbors. To compute coverage at different neighborhood sizes, adapt the retriever to export all other users in descending score order before filtering or taking the top K.

### 3. Train the controller and rank items

The example uses synthetic data to train the controller for two epochs, update the ranker once, and recommend items to user 0. Run it from the repository root.

<details>
<summary><b>Python example with four users and five items</b></summary>

```python
import numpy as np
import scipy.sparse as sp
import torch

from construct_graph import slice_rankings, subgraph_edges
from data_utils import prepare_features, prepare_train_matrix, user_stats, validate_rankings
from granularity_controller import coverage_labels, train_controller
from gnn import AdeptRanker, rank_candidates, training_loss

torch.manual_seed(42)
rng = np.random.default_rng(42)

# Each row contains one user's training interactions.
train = prepare_train_matrix(sp.csr_matrix([
    [1, 0, 0, 0, 0],
    [1, 1, 1, 0, 0],
    [1, 0, 1, 1, 0],
    [0, 1, 0, 1, 1],
]))
users, items = prepare_features(
    rng.normal(size=(4, 8)), rng.normal(size=(5, 8)), train.shape
)
rankings = validate_rankings(
    {0: [2, 1, 3], 1: [0, 2, 3], 2: [0, 1, 3], 3: [1, 2, 0]}, len(users)
)

# Learn how many neighbors to retrieve for each user.
bounds = dict(k_min=1, k_max=3)
labels = coverage_labels(train, rankings, k_step=1, theta=0.7, **bounds)
controller = train_controller(train, users, labels, epochs=2, **bounds)
sizes = controller.predict_k(users, torch.from_numpy(user_stats(train)))
neighbors = slice_rankings(rankings, sizes)
edges, _ = subgraph_edges(train, neighbors[0])

# Take one optimization step on user 0's observed item.
model = AdeptRanker(*train.shape, users, items, emb_dim=4, dt=0.5)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
optimizer.zero_grad()
loss = training_loss(model, 0, edges, positive=0, negatives=[2, 3], tau=0.2)
loss.backward()
optimizer.step()

# Rank unseen items in the personalized subgraph.
model.eval()
ranked = rank_candidates(model, 0, edges, users, items, beta=0.1, gamma=0.1)
print(ranked)
```

User 0 has already interacted with item 0, so it is excluded from the output. User 2 is the first neighbor and contributes items 2 and 3.

</details>

## Datasets

- **Netflix** – [LLMRec](https://github.com/HKUDS/LLMRec)
- **Steam** and **Amazon-book** – [RLMRec](https://github.com/HKUDS/RLMRec)

## Reproducibility Notes

- Use training interactions to build user profiles, rankings, coverage labels, and subgraphs. Keep validation and test interactions separate.
- The paper uses `theta=0.7` and four evolution steps. Set `k_max` to at most `U - 1`. The `dt` argument controls the size of each step.
- Tune the neighbor vote weight `beta` and semantic weight `gamma` on the validation set. The graph score receives the remaining weight `1 - beta - gamma`.
- Average `compute_recall_ndcg(ranked, ground_truth, k)` over users with held-out interactions, including users with no candidates.

## Citation

If you use ADEPT in your research, please cite our paper.

```bibtex
@inproceedings{luo2027adept,
  title     = {{ADEPT}: Adaptive Dual-Path Evolution with Per-User Tuning for Graph-Based Recommendation},
  author    = {Luo, Xiaolong and Liu, Bo and Huang, Zihao and Zhang, Shichao and Ye, Jingqi and Han, Fujun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2612.09496}
}
```

## Acknowledgments

We build on [CORONA](https://github.com/BUPT-GAMMA/CORONA) for user retrieval and [RDGCL](https://arxiv.org/abs/2312.16563) for reaction–diffusion contrastive learning. See [NOTICE](NOTICE) for details.

## License

ADEPT is released under the [MIT License](LICENSE).
