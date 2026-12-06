"""Generate fixed-k retrieval artifacts for the w/o AG control."""
import argparse
import json
from pathlib import Path

import torch

import para as cfg
from build_retrieved_adaptive import slice_rankings
from data_utils import load_pickle, load_rankings, load_train_matrix


def mean_label_k(labels):
    if not labels:
        raise ValueError('Training granularity labels are empty')
    values = [int(k) for k in labels.values()]
    if min(values) < 1:
        raise ValueError('Training granularity labels must be positive')
    return max(1, int(sum(values) / len(values) + 0.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('k', type=int, nargs='*')
    parser.add_argument('--mean', action='store_true', help='Use the rounded mean training pseudo-label')
    args = parser.parse_args()
    if bool(args.k) == args.mean:
        parser.error('Supply fixed k values or --mean')
    matrix = load_train_matrix(Path(cfg.DATA_DIR) / cfg.DATASET_DIR)
    root = Path(cfg.MODEL_STATES_DIR)
    rankings = load_rankings(root / 'train_full_rankings.pth', matrix.shape[0])
    sizes = args.k
    if args.mean:
        labels = load_pickle(root / 'user_to_best_k.pkl')
        sizes = [mean_label_k(labels)]
        (root / 'mean_granularity.json').write_text(json.dumps({'fixed_k': sizes[0]}, indent=2) + '\n')
    for k in sizes:
        result = slice_rankings(rankings, dict.fromkeys(rankings, k))
        tag = 'mean' if args.mean else str(k)
        path = root / f'retrieved_nodes_{tag}_all.pth'
        torch.save(result, path)
        print(f'Wrote {path} ({len(result)} users)')


if __name__ == '__main__':
    main()
