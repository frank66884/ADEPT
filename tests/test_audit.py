"""Numerical checks for semantic features, ablations and execution settings."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import para as cfg
from build_retrieved_for_k import mean_label_k
from data_utils import load_features, save_pickle
from gnn import AdeptRanker, load_model, public_config
from main import Trainer
_spec = importlib.util.spec_from_file_location('adept_smoke_fixture', ROOT / 'scripts' / 'smoke_test.py')
_fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_fixture)
create_fixture = _fixture.create_fixture


class AuditTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)

    def test_lightgcn_matches_dense_layer_average(self):
        edges = torch.tensor([[0, 0, 1, 2, 2], [0, 1, 1, 2, 3]])
        adjacency = torch.zeros(7, 7)
        adjacency[edges[0], edges[1] + 3] = 1
        adjacency[edges[1] + 3, edges[0]] = 1
        degree = adjacency.sum(1)
        adjacency /= (degree[:, None] * degree[None, :]).sqrt()
        with patch.object(cfg, 'USE_DUAL_EVO', False), patch.object(cfg, 'GNN_N_LAYERS', 2):
            model = AdeptRanker(3, 4, torch.randn(3, 6), torch.randn(4, 6), 2, initialize=False).eval()
            initial = torch.cat([model.user_emb.weight, model.item_emb.weight])
            expected = (initial + adjacency @ initial + adjacency @ adjacency @ initial) / 3
            user, items = model.forward_subgraph(0, edges)
            torch.testing.assert_close(user, expected[0])
            torch.testing.assert_close(items, expected[3:])
            _, _, _, views = model.forward_subgraph(0, edges, (1, [2]))
            self.assertIsNone(views)

    def test_mean_granularity_uses_training_labels(self):
        self.assertEqual(mean_label_k({0: 50, 1: 100, 2: 300}), 150)
        self.assertEqual(mean_label_k({0: 1, 1: 2}), 2)
        with self.assertRaises(ValueError):
            mean_label_k({})

    def test_fully_dropped_graph_keeps_euler_semantics(self):
        model = AdeptRanker(2, 2, torch.randn(2, 4), torch.randn(2, 4), 2, initialize=False).train()
        users, items = torch.randn(2, 2), torch.randn(2, 2)
        nodes = torch.tensor([0, 1])
        with patch.object(cfg, 'RDG_DT', .25), patch.object(cfg, 'GNN_EDGE_DROPOUT', .6), \
                patch('torch.rand_like', side_effect=lambda values: torch.ones_like(values)):
            u, i, bu, bi, ru, ri = model._rdg_evolution(users, items, nodes, nodes, torch.ones(2), 3)
        torch.testing.assert_close(u, users * .75**3)
        torch.testing.assert_close(i, items * .75**3)
        torch.testing.assert_close(bu, users)
        torch.testing.assert_close(bi, items)
        torch.testing.assert_close(ru, users)
        torch.testing.assert_close(ri, items)

    def test_checkpoint_roundtrip_checks_evolution(self):
        users, items = torch.randn(3, 6), torch.randn(4, 6)
        model = AdeptRanker(3, 4, users, items, 2, initialize=False).eval()
        data = type('Fixture', (), {'n_users': 3, 'n_items': 4, 'user_feat': users, 'item_feat': items})()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'ranker.pth'
            torch.save({'config': public_config(), 'model_state_dict': model.state_dict()}, path)
            loaded = load_model(data, path, torch.device('cpu'))
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, loaded.state_dict()[key])
            with patch.object(cfg, 'RDG_DT', cfg.RDG_DT + .1), self.assertRaises(ValueError):
                load_model(data, path, torch.device('cpu'))

    def test_make_arguments_override_environment_and_preset(self):
        if not shutil.which('make'):
            self.skipTest('make is required for the workflow configuration check')
        recipe = 'probe:\n\t@$(RUN) $(PYTHON) -c "import json,para; print(json.dumps([para.GNN_EMB_DIM,para.DATASET_DIR]))"\n'
        env = {**os.environ, 'GNN_EMB_DIM': '999'}
        result = subprocess.run(['make', '-s', '-f', 'Makefile', '-f', '-', 'probe',
                                 f'PYTHON={sys.executable}', 'CONFIG=configs/amazon.env', 'GNN_EMB_DIM=7'],
                                input=recipe, cwd=ROOT, env=env, text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(result.stdout), [7, 'amazon'])

    def test_invalid_step_count_has_configuration_error(self):
        env = {**os.environ, 'RDG_STEPS': '0'}
        result = subprocess.run([sys.executable, '-c', 'import para'], cwd=ROOT, env=env,
                                text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('RDG_STEPS must be positive', result.stderr)

    def test_item_features_average_all_attributes(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            save_pickle(np.ones((2, 3), dtype=np.float32), base / 'augmented_user_init_embedding_final')
            shared = np.ones((4, 3), dtype=np.float32)
            save_pickle({'year': shared, 'title': shared, 'genre': shared * 4}, base / 'augmented_total_embed_dict')
            users, items = load_features(base, (2, 4))
            torch.testing.assert_close(users, torch.ones(2, 3))
            torch.testing.assert_close(items, torch.ones(4, 3) * 2)

    def test_ranking_export_is_independent_of_test_targets(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            create_fixture(root / 'toy')
            states = root / 'states'
            states.mkdir()
            with patch.object(cfg, 'DATA_DIR', str(root)), patch.object(cfg, 'DATASET_DIR', 'toy'), \
                    patch.object(cfg, 'MODEL_STATES_DIR', str(states)), patch.object(cfg, 'TOP_K', 3), \
                    patch('main.tqdm', side_effect=lambda iterable, **kwargs: iterable), contextlib.redirect_stdout(io.StringIO()):
                trainer = Trainer(torch.device('cpu'))
                torch.save(trainer.model.state_dict(), trainer.checkpoint)
                trainer.retrieve()
                before = torch.load(states / 'train_full_rankings.pth', weights_only=False)
                (root / 'toy' / 'test.json').unlink()
                trainer.retrieve()
                after = torch.load(states / 'train_full_rankings.pth', weights_only=False)
            self.assertEqual(set(before), set(range(12)))
            for uid in before:
                torch.testing.assert_close(before[uid], after[uid])


if __name__ == '__main__':
    unittest.main()
