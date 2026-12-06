"""Construct each personalized bipartite subgraph from training interactions."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import HeteroData
from tqdm import tqdm

import para as cfg
from data_utils import load_train_matrix, save_pickle


def subgraph_edges(matrix, users):
    users = np.asarray(users, dtype=np.int64)
    if len(np.unique(users)) != len(users) or np.any(users < 0) or np.any(users >= matrix.shape[0]):
        raise ValueError('Retrieved user IDs must be unique valid matrix row indices')
    row, col = matrix[users].nonzero()
    # Retain GLOBAL item IDs. Sliced local columns silently corrupt rankings.
    edges = torch.from_numpy(np.stack([users[row], col])).long()
    return edges, np.unique(col).tolist()


def construct_ui_graph():
    matrix = load_train_matrix(Path(cfg.DATA_DIR) / cfg.DATASET_DIR)
    nodes = torch.load(cfg.RETRIEVED_NODES_PATH, map_location='cpu', weights_only=False)
    nodes = {int(u): torch.as_tensor(row).long().reshape(-1) for u, row in nodes.items()}
    if set(nodes) != set(range(matrix.shape[0])):
        raise ValueError('Retrieval must cover every user before graph construction')
    root = Path(cfg.GRAPHS_DIR)
    root.mkdir(parents=True, exist_ok=True)
    candidates = {}
    for uid, users in tqdm(nodes.items(), desc='Build subgraphs'):
        if uid not in users.tolist():
            raise ValueError(f'Target user {uid} is missing from its subgraph')
        edge_index, items = subgraph_edges(matrix, users.numpy())
        graph = HeteroData()
        graph['user'].num_nodes, graph['item'].num_nodes = matrix.shape
        graph['user', 'interacts', 'item'].edge_index = edge_index
        torch.save(graph, root / f'{uid}.pt')
        candidates[uid] = items
    save_pickle(candidates, cfg.RETRIEVED_PKL)
    print(f'Wrote {len(candidates)} graphs to {root} and candidates to {cfg.RETRIEVED_PKL}')


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    construct_ui_graph()
