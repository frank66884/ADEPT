"""Evaluate one ADEPT checkpoint with the same fusion and metrics as training."""
import argparse
import json
from pathlib import Path

from gnn import AdeptDataset, checkpoint_path, evaluate, load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', nargs='?', type=Path, default=checkpoint_path())
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    data = AdeptDataset()
    metrics = evaluate(load_model(data, args.checkpoint), data, args.split)
    result = json.dumps(metrics, indent=2) + '\n'
    print(result, end='')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result)


if __name__ == '__main__':
    main()
