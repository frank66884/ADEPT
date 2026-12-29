"""ADEPT dual-path graph evolution, ranking objective and per-user fusion."""
import math
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def joint_svd(user_feat, item_feat, emb_dim, seed=42):
    """Project centered joint features onto their top-d right singular vectors."""
    features = torch.cat([user_feat.float(), item_feat.float()], dim=0)
    if not 1 <= emb_dim <= min(features.shape):
        raise ValueError(f'emb_dim={emb_dim} exceeds the joint feature rank bound {min(features.shape)}')
    centered = features - features.mean(dim=0, keepdim=True)
    # Oversampled truncated SVD in the shared, centered semantic feature space.
    with torch.random.fork_rng(devices=[features.device] if features.is_cuda else []):
        torch.random.default_generator.manual_seed(seed)
        if features.is_cuda:
            with torch.cuda.device(features.device):
                torch.cuda.manual_seed(seed)
        _, _, vectors = torch.pca_lowrank(centered, q=min(emb_dim + 16, *centered.shape),
                                         center=False, niter=4)
    projected = centered @ vectors[:, :emb_dim]
    return projected[:len(user_feat)], projected[len(user_feat):]


class AdeptRanker(nn.Module):
    """Shared embeddings with personalized graph evolution and contrastive views."""
    def __init__(self, n_users, n_items, user_feat, item_feat, emb_dim, *,
                 dt, steps=4, edge_dropout=0.6, alpha_a=0.0, alpha_b=1.0, seed=42):
        super().__init__()
        if steps < 1 or not math.isfinite(dt) or dt <= 0 or not 0 <= edge_dropout < 1:
            raise ValueError('Invalid step count, step size or edge dropout')
        if len(user_feat) != n_users or len(item_feat) != n_items:
            raise ValueError('Feature rows must match the numbers of users and items')
        self.n_users, self.n_items = n_users, n_items
        self.dt, self.steps, self.edge_dropout = dt, steps, edge_dropout
        with torch.no_grad():
            users, items = joint_svd(user_feat, item_feat, emb_dim, seed)
        self.user_emb = nn.Embedding.from_pretrained(users.contiguous(), freeze=False)
        self.item_emb = nn.Embedding.from_pretrained(items.contiguous(), freeze=False)
        self.alpha_a = nn.Parameter(users.new_tensor(float(alpha_a)))
        self.alpha_b = nn.Parameter(users.new_tensor(float(alpha_b)))

    def _adaptive_alpha(self, degree):
        return torch.sigmoid(self.alpha_a + self.alpha_b / degree.clamp(min=1).sqrt())

    @staticmethod
    def _bipartite_diffusion(users, items, src_u, src_i, weight):
        user_agg, item_agg = torch.zeros_like(users), torch.zeros_like(items)
        user_agg.index_add_(0, src_u, items[src_i] * weight.unsqueeze(1))
        item_agg.index_add_(0, src_i, users[src_u] * weight.unsqueeze(1))
        return user_agg, item_agg

    def _drop_edges(self, src_u, src_i, edge_weight, n_users, n_items):
        if self.training and self.edge_dropout > 0 and len(src_u):
            spread = edge_weight.max() - edge_weight.min()
            norm = (edge_weight - edge_weight.min()) / spread if spread > 1e-8 else torch.ones_like(edge_weight)
            keep = torch.rand_like(edge_weight) < 1 - self.edge_dropout * norm
            src_u, src_i = src_u[keep], src_i[keep]
            degree_u = torch.bincount(src_u, minlength=n_users).float().clamp(min=1)
            degree_i = torch.bincount(src_i, minlength=n_items).float().clamp(min=1)
            edge_weight = (degree_u[src_u] * degree_i[src_i]).rsqrt()
        return src_u, src_i, edge_weight

    def _rdg_evolution(self, user_x, item_x, src_u, src_i, edge_weight, steps):
        degree_u = torch.bincount(src_u, minlength=len(user_x)).float()
        degree_i = torch.bincount(src_i, minlength=len(item_x)).float()
        alpha_u = self._adaptive_alpha(degree_u).unsqueeze(1)
        alpha_i = self._adaptive_alpha(degree_i).unsqueeze(1)
        # Adaptive alpha uses degrees before the shared training-time DropEdge.
        src_u, src_i, edge_weight = self._drop_edges(src_u, src_i, edge_weight, len(user_x), len(item_x))
        users, items = user_x, item_x
        sum_bu, sum_bi = torch.zeros_like(users), torch.zeros_like(items)
        sum_ru, sum_ri = torch.zeros_like(users), torch.zeros_like(items)
        for _ in range(steps):
            bu, bi = self._bipartite_diffusion(users, items, src_u, src_i, edge_weight)
            abu, abi = self._bipartite_diffusion(bu, bi, src_u, src_i, edge_weight)
            ru, ri = bu - abu, bi - abi
            users = users + self.dt * (bu - users + alpha_u * ru)
            items = items + self.dt * (bi - items + alpha_i * ri)
            sum_bu, sum_bi = sum_bu + bu, sum_bi + bi
            sum_ru, sum_ri = sum_ru + ru, sum_ri + ri
        return users, items, user_x + sum_bu, item_x + sum_bi, user_x + sum_ru, item_x + sum_ri

    def forward_subgraph(self, uid, edge_index_ui, need_item_ids=None):
        # Include the target even when it has zero training degree.
        unique_users = torch.cat([edge_index_ui[0], edge_index_ui.new_tensor([uid])]).unique()
        unique_items, local_i = edge_index_ui[1].unique(return_inverse=True)
        local_u = torch.searchsorted(unique_users, edge_index_ui[0])
        user_x, item_x = self.user_emb(unique_users), self.item_emb(unique_items)
        degree_u = torch.bincount(local_u, minlength=len(unique_users)).float().clamp(min=1)
        degree_i = torch.bincount(local_i, minlength=len(unique_items)).float().clamp(min=1)
        weight = (degree_u[local_u] * degree_i[local_i]).rsqrt()
        users, items, bu, bi, ru, ri = self._rdg_evolution(
            user_x, item_x, local_u, local_i, weight, self.steps)
        views = (bu, bi, ru, ri)
        h_u = users[torch.searchsorted(unique_users, unique_users.new_tensor(uid))]
        if need_item_ids is not None:
            positive, negatives = need_item_ids
            requested = edge_index_ui.new_tensor([int(positive)] + list(negatives))
            lookup = torch.searchsorted(unique_items, requested)
            embeddings = self.item_emb(requested)
            if len(unique_items):
                safe = lookup.clamp(max=len(unique_items) - 1)
                in_subgraph = (lookup < len(unique_items)) & (unique_items[safe] == requested)
                embeddings[in_subgraph] = items[safe[in_subgraph]]
            return h_u, embeddings[0], embeddings[1:], views
        all_items = self.item_emb.weight.clone()
        all_items[unique_items] = items
        return h_u, all_items


def ranking_softmax_loss(user, positive, negatives, temperature=1.0):
    logits = torch.cat([(user * positive).sum().unsqueeze(0), negatives @ user]) / temperature
    return F.cross_entropy(logits.unsqueeze(0), torch.zeros(1, dtype=torch.long, device=logits.device))


def info_nce_loss(diffusion, reaction, tau, block_size=256):
    """Exact summed InfoNCE (paper Eq. 11), with bounded logit working memory.

    Checkpointed row blocks recompute logits during backward.
    The user and item losses are averaged by the training objective.
    """
    if len(diffusion) == 0:
        return (diffusion.sum() + reaction.sum()) * 0
    left, right = F.normalize(diffusion, dim=1), F.normalize(reaction, dim=1)

    def block_loss(rows, all_rows, targets):
        return F.cross_entropy(rows @ all_rows.T / tau, targets, reduction='sum')

    loss = left.sum() * 0
    for start in range(0, len(left), block_size):
        rows = left[start:start + block_size]
        targets = torch.arange(start, start + len(rows), device=left.device)
        if torch.is_grad_enabled() and (left.requires_grad or right.requires_grad):
            loss = loss + checkpoint(block_loss, rows, right, targets, use_reentrant=False)
        else:
            loss = loss + block_loss(rows, right, targets)
    return loss


def minmax(scores):
    if scores.numel() == 0:
        return scores
    return (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)


def fuse_scores(gnn, cf, semantic, beta, gamma):
    if not (beta >= 0 and gamma >= 0 and beta + gamma <= 1):
        raise ValueError('Fusion weights must be nonnegative and sum to at most one')
    return (1 - beta - gamma) * minmax(gnn) + beta * minmax(cf) + gamma * minmax(semantic)


def sample_negatives(uid, pos_items, candidate_items, n, n_items):
    pos_items = set(map(int, pos_items))
    pool = sorted(set(map(int, candidate_items)) - pos_items)
    if len(pool) < n:
        pool = [i for i in range(n_items) if i not in pos_items]
    if not pool:
        return []  # Never substitute a positive when the catalog is exhausted.
    return random.sample(pool, min(n, len(pool)))


def training_loss(model, uid, edges, positive, negatives, *, tau,
                  temperature=0.85, lambda_cl=1.0, lambda_l2=1e-5):
    """One sampled-softmax example with the two contrastive views (Eqs. 11, 16–17)."""
    if not (temperature > 0 and tau > 0):
        raise ValueError('Temperatures must be positive')
    if not len(negatives):
        raise ValueError('At least one negative item is required')
    user, pos, neg, views = model.forward_subgraph(uid, edges, (positive, negatives))
    ranking = ranking_softmax_loss(user, pos, neg, temperature)
    bu, bi, ru, ri = views
    contrastive = (info_nce_loss(bu, ru, tau) + info_nce_loss(bi, ri, tau)) * 0.5
    l2 = model.user_emb.weight[uid].square().sum() + model.item_emb.weight[positive].square().sum()
    loss = ranking + lambda_cl * contrastive + lambda_l2 * l2
    if not torch.isfinite(loss):
        raise FloatingPointError(f'Non-finite loss for user {uid}. Check input features and dt.')
    return loss


@torch.no_grad()
def rank_candidates(model, uid, edges, user_feat, item_feat, *, beta, gamma):
    """Rank unseen subgraph items using structural, CF and semantic scores (Eqs. 12–15)."""
    if model.training:
        raise ValueError('Call model.eval() before ranking')
    src, dst = edges
    candidates = dst.unique(sorted=True)
    candidates = candidates[~torch.isin(candidates, dst[src == uid])]
    if not len(candidates):
        return []
    user, items = model.forward_subgraph(uid, edges)
    gnn = items[candidates] @ user
    votes = torch.bincount(dst[src != uid], minlength=model.n_items)
    cf = votes[candidates].to(gnn.dtype)
    semantic = F.normalize(item_feat[candidates], dim=1) @ F.normalize(user_feat[uid], dim=0)
    scores = fuse_scores(gnn, cf, semantic, beta, gamma)
    order = torch.argsort(scores, descending=True, stable=True)
    return candidates[order].tolist()


def compute_recall_ndcg(ranked_list, gt_items, k):
    truth = set(gt_items)
    hits = [int(i in truth) for i in ranked_list[:k]]
    recall = sum(hits) / len(truth) if truth else 0.0
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(truth), k)))
    return recall, dcg / ideal if ideal else 0.0
