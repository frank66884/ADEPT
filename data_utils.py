"""Training-graph data contract and shared feature/statistic preparation."""
import json
import pickle
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch


def load_pickle(path):
    # Dataset/checkpoint files must come from a trusted source (pickle is executable).
    with open(path, 'rb') as handle:
        return pickle.load(handle)


def save_pickle(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_train_matrix(base):
    matrix = load_pickle(Path(base) / 'train_mat')
    if not sp.issparse(matrix) or len(matrix.shape) != 2:
        raise ValueError('train_mat must be a scipy sparse user-item matrix')
    matrix = matrix.tocsr().astype(np.float32)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.shape[0] < 2 or matrix.shape[1] < 1 or not np.isfinite(matrix.data).all() or np.any(matrix.data <= 0):
        raise ValueError('train_mat needs at least two users, one item and positive entries')
    matrix.data[:] = 1
    matrix.sort_indices()
    return matrix


def load_split(base, name, shape):
    with (Path(base) / f'{name}.json').open() as handle:
        raw = json.load(handle)
    result = {}
    for key, values in raw.items():
        uid = int(key)
        items = [int(i) for i in values]
        if not 0 <= uid < shape[0] or any(not 0 <= i < shape[1] for i in items):
            raise ValueError(f'{name}.json contains IDs outside train_mat dimensions')
        if len(set(items)) != len(items):
            raise ValueError(f'{name}.json contains duplicate items for user {uid}')
        result[str(uid)] = items
    return result


def load_features(base, shape):
    users = np.asarray(load_pickle(Path(base) / 'augmented_user_init_embedding_final'), dtype=np.float32)
    attrs = load_pickle(Path(base) / 'augmented_total_embed_dict')
    arrays = list(attrs.values()) if isinstance(attrs, dict) else [attrs]
    if not arrays:
        raise ValueError('Item attribute embeddings are empty')
    # Every attribute contributes once, including equal-valued attributes (paper Eq. 1).
    items = np.stack([np.asarray(a, dtype=np.float32) for a in arrays]).mean(axis=0)
    if users.ndim != 2 or items.ndim != 2 or users.shape[0] != shape[0] or items.shape[0] != shape[1]:
        raise ValueError('Feature rows must match train_mat; remap IDs before training')
    if users.shape[1] != items.shape[1] or not np.isfinite(users).all() or not np.isfinite(items).all():
        raise ValueError('User/item features must be finite and have the same dimension')
    return torch.from_numpy(users), torch.from_numpy(items)


def cointeraction_users(matrix, uid, inverse=None):
    inverse = matrix.T.tocsr() if inverse is None else inverse
    users = np.unique(inverse[matrix[uid].indices].indices)
    return users[users != uid]


def user_stats(matrix):
    counts = matrix.getnnz(axis=1).astype(np.float32)
    # Avoid materializing a dense user-user matrix.
    inverse = matrix.T.tocsr()
    degree = np.array([len(cointeraction_users(matrix, u, inverse)) for u in range(matrix.shape[0])], dtype=np.float32)
    return np.stack([counts, degree], axis=1)


def load_rankings(path, n_users):
    raw = torch.load(path, map_location='cpu', weights_only=False)
    rankings = {int(u): torch.as_tensor(r, dtype=torch.long).reshape(-1) for u, r in raw.items()}
    if set(rankings) != set(range(n_users)):
        raise ValueError('Full rankings must include every matrix user, including zero-history users')
    for uid, row in rankings.items():
        if len(row) != n_users - 1 or row.unique().numel() != len(row) or (row == uid).any() or (row < 0).any() or (row >= n_users).any():
            raise ValueError(f'Invalid full ranking for user {uid}: expected all other users exactly once')
    return rankings
