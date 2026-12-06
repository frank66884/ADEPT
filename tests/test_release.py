"""Dataset isolation, preset fidelity and Git upload exclusions."""
import importlib.util
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import para as cfg
from gnn import evaluate


def module_from_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReleaseTests(unittest.TestCase):
    def test_presets_match_appendix(self):
        runner = module_from_script('run')
        for dataset, dim, dt, beta, gamma, epochs, tau in [
            ('netflix', '128', '0.5', '0.03', '0.04', '60', '0.2'),
            ('steam', '384', '2.0', '0.02', '0.06', '200', '0.1'),
            ('amazon', '384', '2.0', '0.17', '0.13', '200', '0.1'),
        ]:
            env = runner.read_env(ROOT / 'configs' / f'{dataset}.env')
            self.assertEqual([env[k] for k in ('GNN_EMB_DIM', 'RDG_DT', 'GNN_CF_WEIGHT', 'GNN_SEM_WEIGHT', 'GNN_EPOCHS', 'RDG_TAU')],
                             [dim, dt, beta, gamma, epochs, tau])
            self.assertEqual(env['GNN_EDGE_DROPOUT'], '0.6')
            self.assertEqual(env['GNN_PATIENCE'], '5')

    def test_env_parser_preserves_quoted_values_without_execution(self):
        runner = module_from_script('run')
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'example.env'
            path.write_text('VALUE="a # b" # comment\nEMPTY=\nexport NUMBER=3\nLITERAL="$(do_not_execute)"\n')
            self.assertEqual(runner.read_env(path), {'VALUE': 'a # b', 'EMPTY': '', 'NUMBER': '3', 'LITERAL': '$(do_not_execute)'})

    def test_output_paths_are_isolated_for_all_stages(self):
        env = {**os.environ, 'OUTPUT_DIR': 'fixture_outputs', 'DATASET_DIR': 'steam', 'EXP_NAME': 'run_b'}
        code = 'import json,para; print(json.dumps([para.MODEL_STATES_DIR,para.GRAPHS_DIR,para.RETRIEVED_PKL,para.RETRIEVED_NODES_PATH]))'
        paths = json.loads(subprocess.check_output([sys.executable, '-c', code], cwd=ROOT, env=env, text=True))
        self.assertTrue(all(p.startswith('fixture_outputs/steam/run_b/') for p in paths))

    def test_gitignore_excludes_local_artifacts(self):
        if not shutil.which('git'):
            self.skipTest('git is required to check repository ignore rules')
        ignored = ['.env', '.env.local', 'data/train.json', 'outputs/run/model.pth',
                   'logs/train.log', '__pycache__/model.pyc', '.venv/bin/python']
        public = ['.env.example', 'configs/amazon.env', 'README.md', 'gnn.py']
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            shutil.copy2(ROOT / '.gitignore', folder / '.gitignore')
            subprocess.run(['git', 'init', '-q'], cwd=folder, check=True)
            for name in ignored + public:
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            result = subprocess.run(['git', 'ls-files', '--others', '--ignored', '--exclude-standard'],
                                    cwd=folder, text=True, capture_output=True, check=True)
            self.assertEqual(set(result.stdout.splitlines()), set(ignored))

    def test_candidate_ranking_never_injects_ground_truth(self):
        class FakeRanker(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1))

            def forward_subgraph(self, uid, edges):
                return torch.tensor([1., 0.]), torch.tensor([[99., 0.], [1., 0.], [100., 0.]])

        data = SimpleNamespace(
            user_feat=torch.tensor([[1., 0.], [0., 1.]]),
            item_feat=torch.tensor([[1., 0.], [0., 1.], [1., 1.]]),
            val={'0': [1]}, test={'0': [2], '1': [2]},
            items_retrieved={0: [0, 1], 1: []}, train_pos={0: {0}, 1: set()},
            train_mat=sp.csr_matrix([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
            retrieved_nodes={0: torch.tensor([0, 1]), 1: torch.tensor([1])},
            edge_index=lambda uid: torch.tensor([[0, 1], [0, 1]]))
        # Test item 2 has the highest global score but is absent from candidates.
        # Both target users, including the empty-candidate user, must score zero.
        with patch.object(cfg, 'GNN_CF_WEIGHT', 0.), patch.object(cfg, 'GNN_SEM_WEIGHT', 0.):
            result = evaluate(FakeRanker(), data, 'test', [10])
            self.assertEqual(result['R@10'], 0.)
            self.assertEqual(result['n_users'], 2)
            self.assertEqual(result['n_empty_candidates'], 1)
            self.assertEqual(evaluate(FakeRanker(), data, 'val', [10])['R@10'], 1.)

    def test_dataset_checker_rejects_val_test_overlap(self):
        smoke = module_from_script('smoke_test')
        checker = module_from_script('check_data')
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            smoke.create_fixture(base)
            checker.inspect(base, 16)
            (base / 'test.json').write_text((base / 'val.json').read_text())
            with self.assertRaisesRegex(ValueError, 'Overlapping splits'):
                checker.inspect(base, 16)


if __name__ == '__main__':
    unittest.main()
