#!/usr/bin/env python3
"""Validate the processed dataset before launching long training jobs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import para as cfg
from data_utils import load_features, load_split, load_train_matrix


def inspect(base, expected_dim=1536):
    matrix = load_train_matrix(base)
    splits = {name: load_split(base, name, matrix.shape) for name in ('train', 'val', 'test')}
    users, items = load_features(base, matrix.shape)
    if expected_dim and users.shape[1] != expected_dim:
        raise ValueError(f'Expected feature dimension {expected_dim}, got {users.shape[1]}')
    for uid in range(matrix.shape[0]):
        observed = set(splits['train'].get(str(uid), []))
        if observed != set(matrix[uid].indices):
            raise ValueError(f'train.json does not match train_mat for user {uid}')
        val, test = (set(splits[name].get(str(uid), [])) for name in ('val', 'test'))
        if observed & (val | test) or val & test:
            raise ValueError(f'Overlapping splits for user {uid}')
    return {'users': matrix.shape[0], 'items': matrix.shape[1], 'training_interactions': matrix.nnz,
            'zero_history_users': int((matrix.getnnz(axis=1) == 0).sum()), 'feature_dim': users.shape[1],
            'validation_users': sum(bool(x) for x in splits['val'].values()),
            'test_users': sum(bool(x) for x in splits['test'].values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-dim', type=int, default=1536, help='0 accepts alternative dimensions for development')
    args = parser.parse_args()
    print(json.dumps(inspect(Path(cfg.DATA_DIR) / cfg.DATASET_DIR, args.expected_dim), indent=2))


if __name__ == '__main__':
    main()
