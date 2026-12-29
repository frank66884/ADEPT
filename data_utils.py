"""Inputs for ADEPT. All node IDs are zero-based and global."""
import numpy as np
import scipy.sparse as sp
import torch


def prepare_train_matrix(matrix):
    """Return a binary CSR matrix without changing the supplied interactions."""
    if not sp.issparse(matrix) or len(matrix.shape) != 2:
        raise ValueError('Expected a scipy sparse user-item matrix')
    matrix = sp.csr_matrix(matrix, dtype=np.float32, copy=True)
    matrix.sum_duplicates()
    matrix.eliminate_zeros()
    if matrix.shape[0] < 2 or matrix.shape[1] < 1 or not np.isfinite(matrix.data).all() or np.any(matrix.data <= 0):
        raise ValueError('train_mat needs at least two users, one item and positive entries')
    matrix.data[:] = 1
    matrix.sort_indices()
    return matrix


def prepare_features(users, attrs, shape):
    """Average item attributes (Eq. 1) and check both feature matrices."""
    users = np.asarray(users, dtype=np.float32)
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


def validate_rankings(rankings, n_users):
    """Check each user's full ordering of the other users, best first."""
    rankings = {int(u): torch.as_tensor(r, dtype=torch.long, device='cpu').reshape(-1)
                for u, r in rankings.items()}
    if set(rankings) != set(range(n_users)):
        raise ValueError('Full rankings must include every matrix user, including zero-history users')
    for uid, row in rankings.items():
        if (len(row) != n_users - 1 or row.unique().numel() != len(row)
                or (row == uid).any() or (row < 0).any() or (row >= n_users).any()):
            raise ValueError(f'Invalid full ranking for user {uid}: expected all other users exactly once')
    return rankings
