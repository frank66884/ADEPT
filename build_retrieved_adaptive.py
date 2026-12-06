"""Build personalized retrieval sets from controller-predicted granularity."""
import argparse
from pathlib import Path

import numpy as np
import torch

import para as cfg
from data_utils import load_features, load_pickle, load_rankings, load_train_matrix, user_stats
from granularity_controller import GranularityController


def load_k_from_controller(model_states_dir, data_dir, dataset_dir, uids):
    ckpt = torch.load(Path(model_states_dir) / 'granularity_controller.pth', map_location='cpu', weights_only=False)
    model = GranularityController(ckpt['emb_dim'], ckpt['n_stats'], ckpt['hidden'], ckpt['k_min'], ckpt['k_max'])
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    base = Path(data_dir) / dataset_dir
    matrix = load_train_matrix(base)
    embeddings, _ = load_features(base, matrix.shape)
    stats = (torch.from_numpy(user_stats(matrix)) - ckpt['stats_mean']) / ckpt['stats_std']
    result = {}
    uid_list = sorted(int(u) for u in uids)
    # Bounded batches keep controller inference small even for large user sets.
    for start in range(0, len(uid_list), 1024):
        batch = uid_list[start:start + 1024]
        predictions = model.predict_k(embeddings[batch], stats[batch])
        result.update(zip(batch, predictions.tolist()))
    return result


def slice_rankings(rankings, user_to_k):
    missing = set(rankings) - set(user_to_k)
    if missing:
        raise ValueError(f'Missing k for {len(missing)} ranking users; use --source controller for unseen users')
    result = {}
    for uid, ranking in rankings.items():
        k = int(user_to_k[uid])
        if k < 1:
            raise ValueError('Retrieval size must be positive')
        result[uid] = torch.cat([ranking[:k], ranking.new_tensor([uid])]).unique()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['controller', 'labels'], default='controller')
    args = parser.parse_args()
    matrix = load_train_matrix(Path(cfg.DATA_DIR) / cfg.DATASET_DIR)
    state_dir = Path(cfg.MODEL_STATES_DIR)
    rankings = load_rankings(state_dir / 'train_full_rankings.pth', matrix.shape[0])
    if args.source == 'controller':
        sizes = load_k_from_controller(state_dir, cfg.DATA_DIR, cfg.DATASET_DIR, rankings)
    else:
        sizes = {int(u): int(k) for u, k in load_pickle(state_dir / 'user_to_best_k.pkl').items()}
    result = slice_rankings(rankings, sizes)
    path = state_dir / 'retrieved_nodes_adaptive.pth'
    torch.save(result, path)
    print(f'Wrote {path} ({len(result)} users, source={args.source}, mean predicted k={np.mean(list(sizes.values())):.1f})')


if __name__ == '__main__':
    main()
