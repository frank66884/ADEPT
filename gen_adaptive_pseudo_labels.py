"""Coverage pseudo-labels from co-interaction users in train_mat (paper Eq. 2)."""
import argparse
from pathlib import Path

import numpy as np

import para as cfg
from data_utils import cointeraction_users, load_rankings, load_train_matrix, save_pickle


def best_k(ranking, positives, k_min, k_max, k_step, theta):
    if not (1 <= k_min <= k_max and k_step > 0 and 0 <= theta <= 1):
        raise ValueError('Invalid coverage grid or threshold')
    grid = list(range(k_min, k_max + 1, k_step))
    if grid[-1] != k_max:
        grid.append(k_max)
    if not len(positives):
        return k_max  # Undefined denominator: use the declared fallback.
    hits = np.isin(np.asarray(ranking), positives).cumsum()
    for k in grid:
        covered = hits[min(k, len(hits)) - 1] if len(hits) else 0
        if covered / len(positives) >= theta:
            return k
    return k_max


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k-min', type=int, default=cfg.ADAPTIVE_K_MIN)
    parser.add_argument('--k-max', type=int, default=cfg.ADAPTIVE_K_MAX)
    parser.add_argument('--k-step', type=int, default=cfg.ADAPTIVE_K_STEP)
    parser.add_argument('--recall-threshold', type=float, default=cfg.THETA)
    args = parser.parse_args()
    matrix = load_train_matrix(Path(cfg.DATA_DIR) / cfg.DATASET_DIR)
    inverse = matrix.T.tocsr()
    rankings = load_rankings(Path(cfg.MODEL_STATES_DIR) / 'train_full_rankings.pth', matrix.shape[0])
    # Only users with observed training histories supervise the controller.
    labels = {uid: best_k(r.cpu().numpy(), cointeraction_users(matrix, uid, inverse),
                         args.k_min, args.k_max, args.k_step, args.recall_threshold)
              for uid, r in rankings.items() if matrix[uid].nnz}
    if not labels:
        raise ValueError('No users have training interactions')
    path = Path(cfg.MODEL_STATES_DIR) / 'user_to_best_k.pkl'
    save_pickle(labels, path)
    values = list(labels.values())
    print(f'Wrote {path}: {len(labels)} labels; k mean={np.mean(values):.1f}, min={min(values)}, max={max(values)}')


if __name__ == '__main__':
    main()
