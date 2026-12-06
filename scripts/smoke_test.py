#!/usr/bin/env python3
"""Offline CPU end-to-end smoke run on disposable synthetic data.

No dataset downloads, API calls or existing checkpoints are used. --distributed
also exercises two-process gradient synchronization through the Gloo backend.
"""
import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]


def create_fixture(base):
    base.mkdir(parents=True, exist_ok=True)
    n_users, n_items, dim = 12, 32, 16
    train = {str(u): [(2*u) % n_items, (2*u+1) % n_items, (2*u+2) % n_items] for u in range(n_users - 1)}
    train[str(n_users - 1)] = []  # Explicit unseen-history controller inference.
    val = {str(u): [(2*u+7) % n_items] for u in range(n_users)}
    test = {str(u): [(2*u+9) % n_items, (2*u+11) % n_items] for u in range(n_users)}
    for name, values in [('train', train), ('val', val), ('test', test)]:
        (base / f'{name}.json').write_text(json.dumps(values))
    rows, cols = zip(*[(int(u), i) for u, values in train.items() for i in values])
    matrix = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_users, n_items))
    rng = np.random.default_rng(42)
    files = {'train_mat': matrix,
             'augmented_user_init_embedding_final': rng.normal(0, .1, (n_users, dim)).astype(np.float32),
             'augmented_total_embed_dict': {'title': rng.normal(0, .1, (n_items, dim)).astype(np.float32)}}
    for name, value in files.items():
        with (base / name).open('wb') as handle:
            pickle.dump(value, handle)
    (base / 'item_attribute.csv').write_text('item_index,year,title\n' + ''.join(f'{i},2000,Item {i}\n' for i in range(n_items)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--distributed', action='store_true')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='adept-smoke-') as temp:
        root = Path(temp)
        create_fixture(root / 'data' / 'toy')
        # Sanitize method and path overrides so an interactive shell cannot alter the fixture run.
        env = {k: v for k, v in os.environ.items() if not k.startswith(('GNN_', 'RDG_', 'ADAPTIVE_', 'RETRIEVER_', 'OPENAI_', 'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'USE_', 'FIXED_K_'))}
        env.update({'DATA_DIR': str(root / 'data'), 'DATASET_DIR': 'toy', 'OUTPUT_DIR': str(root / 'outputs'),
                    'EXP_NAME': 'smoke', 'CUDA_VISIBLE_DEVICES': '', 'SEED': '42', 'USE_ADAPTIVE_GRANULARITY': '1',
                    'ADAPTIVE_K_MIN': '2', 'ADAPTIVE_K_MAX': '6', 'ADAPTIVE_K_STEP': '2', 'THETA': '0.7',
                    'GNN_EMB_DIM': '4', 'GNN_EPOCHS': '2', 'GNN_BATCH_SIZE': '5', 'GNN_NEG_SAMPLES': '4',
                    'GNN_TRAIN_LAST_N_POSITIVES': '1', 'GNN_EVAL_K': '10,20,50', 'GNN_CF_WEIGHT': '0.17',
                    'GNN_SEM_WEIGHT': '0.13', 'RDG_STEPS': '4', 'RDG_DT': '0.5', 'RDG_TAU': '0.2',
                    'RETRIEVER_EPOCHS': '1', 'RETRIEVER_ACCUM_STEPS': '5', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})

        def run(*command, distributed=False):
            prefix = [sys.executable]
            if distributed:
                prefix += ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2']
            result = subprocess.run([*prefix, *command], cwd=ROOT, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if result.returncode:
                print(result.stdout)
                raise RuntimeError(f'Smoke stage failed: {command[0]} (exit {result.returncode})')
            print(f'PASS {"distributed " if distributed else ""}{" ".join(command)}', flush=True)
            return result.stdout

        stages = 14
        run('scripts/check_data.py', '--expected-dim', '16')
        run('chat_api_query.py', '--dry-run')
        if args.distributed:
            run('scripts/check_distributed.py', distributed=True)
            stages += 1
        run('main.py', '--stage', 'train', distributed=args.distributed)
        run('gen_adaptive_pseudo_labels.py')
        run('train_granularity_controller.py', '--epochs', '2')
        run('build_retrieved_adaptive.py')
        run('construct_graph.py')
        run('gnn.py', distributed=args.distributed)
        result_path = root / 'eval.json'
        run('eval_compare.py', '--output', str(result_path))
        metrics = json.loads(result_path.read_text())
        if metrics['n_users'] != 12 or not all(np.isfinite(v) for v in metrics.values()):
            raise AssertionError('Evaluation lost fixture users or returned non-finite metrics')
        env['GNN_RESUME'], env['GNN_EPOCHS'] = '1', '3'
        run('gnn.py', distributed=args.distributed)
        env.pop('GNN_RESUME')
        env.update({'USE_ADAPTIVE_GRANULARITY': '0', 'TOP_K': '4'})
        run('build_retrieved_for_k.py', '4')
        run('construct_graph.py')
        run('gnn.py', distributed=args.distributed)
        run('eval_compare.py')
        env['GNN_EPOCHS'] = '2'
        env['FIXED_K_MEAN'] = '1'
        run('build_retrieved_for_k.py', '--mean')
        run('construct_graph.py')
        run('gnn.py', distributed=args.distributed)
        run('eval_compare.py')
        stages += 4
        env.update({'USE_ADAPTIVE_GRANULARITY': '1', 'FIXED_K_MEAN': '0'})
        controls = [
            ('without DualEvo', {'USE_DUAL_EVO': '0'}),
            ('without CL', {'RDG_LAMBDA_CL': '0'}),
            ('without MSF', {'GNN_CF_WEIGHT': '0', 'GNN_SEM_WEIGHT': '0'}),
            ('without CF vote', {'GNN_CF_WEIGHT': '0'}),
            ('without semantic', {'GNN_SEM_WEIGHT': '0'}),
        ]
        for name, overrides in controls:
            env.update({'USE_DUAL_EVO': '1', 'RDG_LAMBDA_CL': '1.0',
                        'GNN_CF_WEIGHT': '0.17', 'GNN_SEM_WEIGHT': '0.13'})
            env.update(overrides)
            run('gnn.py', distributed=args.distributed)
            run('eval_compare.py')
            stages += 2
            print(f'PASS ablation {name}', flush=True)
        print(json.dumps({'status': 'passed', 'distributed': args.distributed,
                          'users_evaluated': metrics['n_users'], 'stages': stages}, indent=2))


if __name__ == '__main__':
    main()
