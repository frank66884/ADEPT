"""Personalized bipartite subgraphs from training interactions (Eq. 6)."""
import numpy as np
import torch


def slice_rankings(rankings, user_to_k):
    """Select each predicted prefix and add the target user once."""
    result = {}
    for uid, ranking in rankings.items():
        k = int(user_to_k[uid])
        if not 1 <= k <= len(ranking):
            raise ValueError('Retrieval size is outside the supplied ranking')
        result[uid] = torch.cat([ranking[:k], ranking.new_tensor([uid])]).unique()
    return result


def subgraph_edges(matrix, users):
    users = np.asarray(users, dtype=np.int64)
    if len(np.unique(users)) != len(users) or np.any(users < 0) or np.any(users >= matrix.shape[0]):
        raise ValueError('Retrieved user IDs must be unique valid matrix row indices')
    row, col = matrix[users].nonzero()
    # Retain GLOBAL item IDs. Sliced local columns silently corrupt rankings.
    edges = torch.from_numpy(np.stack([users[row], col])).long()
    return edges, np.unique(col).tolist()
