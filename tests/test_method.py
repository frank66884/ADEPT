"""Independent numerical references for paper formulas and release regressions."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

import para as cfg
from build_retrieved_adaptive import slice_rankings
from construct_graph import subgraph_edges
from data_utils import cointeraction_users, load_rankings, user_stats
from gen_adaptive_pseudo_labels import best_k
from gnn import (AdeptRanker, compute_recall_ndcg, evaluate, fuse_scores, info_nce_loss,
                 joint_svd, minmax, ranking_softmax_loss, sample_negatives)
from granularity_controller import GranularityController
from model import NodeRetrieverModel


class MethodTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_evolution_matches_dense_reference(self):
        model = AdeptRanker(3, 4, torch.randn(3, 6), torch.randn(4, 6), 2, initialize=False).eval()
        src_u, src_i = torch.tensor([0, 0, 1, 2, 2]), torch.tensor([0, 1, 1, 2, 3])
        users, items = torch.randn(3, 2), torch.randn(4, 2)
        degrees = torch.cat([torch.bincount(src_u, minlength=3), torch.bincount(src_i, minlength=4)]).float()
        adjacency = torch.zeros(7, 7)
        adjacency[src_u, src_i + 3] = 1
        adjacency[src_i + 3, src_u] = 1
        adjacency = adjacency / (degrees[:, None] * degrees[None, :]).sqrt()
        initial = torch.cat([users, items])
        current = initial.clone()
        sum_b, sum_r = torch.zeros_like(current), torch.zeros_like(current)
        alpha = torch.sigmoid(model.alpha_a + model.alpha_b / degrees.sqrt()).unsqueeze(1)
        with patch.object(cfg, 'RDG_DT', 0.3):
            for _ in range(3):
                diffusion = adjacency @ current
                reaction = diffusion - adjacency @ diffusion
                current = current + 0.3 * (diffusion - current + alpha * reaction)
                sum_b, sum_r = sum_b + diffusion, sum_r + reaction
            weight = (degrees[src_u] * degrees[src_i + 3]).rsqrt()
            u, i, bu, bi, ru, ri = model._rdg_evolution(users, items, src_u, src_i, weight, 3)
        torch.testing.assert_close(torch.cat([u, i]), current)
        torch.testing.assert_close(torch.cat([bu, bi]), initial + sum_b)
        torch.testing.assert_close(torch.cat([ru, ri]), initial + sum_r)
        (u.sum() + i.square().sum()).backward()
        self.assertIsNotNone(model.alpha_a.grad)
        self.assertIsNotNone(model.alpha_b.grad)

    def test_svd_uses_centered_joint_space(self):
        features = torch.randn(10, 6) + 7
        users, items = joint_svd(features[:4], features[4:], 3)
        centered = features - features.mean(0)
        _, _, vt = torch.linalg.svd(centered, full_matrices=False)
        expected = centered @ vt[:3].T
        actual = torch.cat([users, items])
        # Singular-vector signs are arbitrary; inner products must agree.
        torch.testing.assert_close(actual @ actual.T, expected @ expected.T, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(actual.mean(0), torch.zeros(3), atol=2e-6, rtol=0)

    def test_block_infonce_value_and_gradient(self):
        left = torch.randn(7, 3, requires_grad=True)
        right = torch.randn(7, 3, requires_grad=True)
        actual = info_nce_loss(left, right, .2, block_size=2)
        expected = F.cross_entropy(F.normalize(left, dim=1) @ F.normalize(right, dim=1).T / .2,
                                   torch.arange(7), reduction='sum')
        torch.testing.assert_close(actual, expected)
        actual_grads = torch.autograd.grad(actual, (left, right), retain_graph=True)
        expected_grads = torch.autograd.grad(expected, (left, right))
        for a, e in zip(actual_grads, expected_grads):
            torch.testing.assert_close(a, e)

    def test_sampled_softmax_reference(self):
        user, pos, negatives = torch.randn(3), torch.randn(3), torch.randn(5, 3)
        scores = torch.cat([(user * pos).sum().unsqueeze(0), negatives @ user]) / .7
        expected = -scores[0] + torch.logsumexp(scores, 0)
        torch.testing.assert_close(ranking_softmax_loss(user, pos, negatives, .7), expected)

    def test_calibration_including_cf_minimum(self):
        zeros = minmax(torch.ones(4) * 9)
        torch.testing.assert_close(zeros, torch.zeros(4))
        gnn = torch.tensor([1., 3., 2.])
        cf, sem = torch.tensor([5., 6., 7.]), torch.tensor([8., 2., 5.])
        expected = .7 * torch.tensor([0., 1., .5]) + .2 * torch.tensor([0., .5, 1.]) + .1 * torch.tensor([1., 0., .5])
        torch.testing.assert_close(fuse_scores(gnn, cf, sem, .2, .1), expected)

    def test_coverage_uses_all_cointeraction_users(self):
        matrix = sp.csr_matrix([[1, 1, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
        positives = cointeraction_users(matrix, 0)
        self.assertEqual(set(positives), {1, 2})
        self.assertEqual(best_k([3, 1, 2], positives, 1, 3, 1, .7), 3)
        self.assertEqual(best_k([3, 1, 2], positives, 1, 3, 1, .5), 2)
        self.assertEqual(best_k([3], positives, 1, 3, 2, 1), 3)
        self.assertEqual(best_k([3, 1, 2], positives, 1, 3, 1, 0), 1)
        self.assertEqual(best_k([3, 1, 2], [], 1, 3, 1, .7), 3)
        np.testing.assert_array_equal(user_stats(matrix)[0], [2, 2])

    def test_controller_architecture_and_bounds(self):
        model = GranularityController(6, k_min=2, k_max=11)
        self.assertEqual(model.mlp[0].out_features, 256)
        self.assertEqual(model.mlp[2].out_features, 128)
        prediction = model.predict_k(torch.randn(8, 6), torch.randn(8, 2))
        self.assertTrue(((prediction >= 2) & (prediction <= 11)).all())
        self.assertEqual(prediction.dtype, torch.long)

    def test_retrieval_preserves_order_and_source(self):
        rankings = {0: torch.tensor([3, 2, 1]), 1: torch.tensor([2, 0, 3])}
        result = slice_rankings(rankings, {0: 2, 1: 1})
        self.assertEqual(set(result[0].tolist()), {0, 3, 2})
        self.assertEqual(set(result[1].tolist()), {1, 2})
        with self.assertRaises(ValueError):
            slice_rankings(rankings, {0: 2})

    def test_subgraph_retains_global_items(self):
        matrix = sp.csr_matrix(([1, 1, 1], ([0, 1, 2], [2, 7, 9])), shape=(3, 10))
        edges, items = subgraph_edges(matrix, [0, 2])
        self.assertEqual(edges.tolist(), [[0, 2], [2, 9]])
        self.assertEqual(items, [2, 9])

    def test_zero_degree_target(self):
        model = AdeptRanker(3, 4, torch.randn(3, 6), torch.randn(4, 6), 2, initialize=False).eval()
        user, items = model.forward_subgraph(2, torch.tensor([[0, 1], [1, 3]]))
        self.assertTrue(torch.isfinite(user).all())
        self.assertEqual(items.shape, (4, 2))
        model.forward_subgraph(2, torch.empty((2, 0), dtype=torch.long), (1, [2, 3]))

    def test_negative_exclusion_and_exhausted_catalog(self):
        negatives = sample_negatives(0, {0, 1}, [0, 2, 2], 10, 4)
        self.assertEqual(set(negatives), {2, 3})
        self.assertEqual(sample_negatives(0, {0, 1}, [], 10, 2), [])

    def test_multi_positive_recall_and_ndcg(self):
        recall, ndcg = compute_recall_ndcg([3, 1, 4, 2], [1, 2], 3)
        self.assertEqual(recall, .5)
        self.assertAlmostEqual(ndcg, (1 / np.log2(3)) / (1 + 1 / np.log2(3)))

    def test_retriever_loss_is_stable(self):
        model = NodeRetrieverModel(4, 2)
        transformed = torch.ones(5, 4) * 10000
        loss = model.compute_loss(torch.ones(4), torch.tensor([1, 2]), transformed)
        self.assertTrue(torch.isfinite(loss))
        loss, nodes, ranking = model(torch.randn(5, 4), 0, torch.ones(5), [1], True)
        self.assertNotIn(0, ranking.tolist())
        self.assertEqual(set(ranking.tolist()), {1, 2, 3, 4})
        self.assertIn(0, nodes.tolist())

    def test_invalid_rankings_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'ranking.pth'
            torch.save({0: torch.tensor([1, 1]), 1: torch.tensor([0, 2]), 2: torch.tensor([0, 1])}, path)
            with self.assertRaises(ValueError):
                load_rankings(path, 3)


if __name__ == '__main__':
    unittest.main()
