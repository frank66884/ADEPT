"""ADEPT ranker: joint SVD initialization, dual-path evolution and calibrated fusion.

Graph edges and negative-sampling exclusions come from train_mat.
Checkpoints are selected by validation Recall@10.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

import para as cfg
from data_utils import load_features, load_pickle, load_split, load_train_matrix
from runtime import broadcast_object, device, set_seed, setup, sync_gradients

DEVICE = device()


class AdeptDataset:
    def __init__(self):
        self.base = Path(cfg.DATA_DIR) / cfg.DATASET_DIR
        self.train_mat = load_train_matrix(self.base)
        self.n_users, self.n_items = self.train_mat.shape
        self.train = load_split(self.base, 'train', self.train_mat.shape)
        self.val = load_split(self.base, 'val', self.train_mat.shape)
        self.test = load_split(self.base, 'test', self.train_mat.shape)
        self.user_feat, self.item_feat = load_features(self.base, self.train_mat.shape)
        self.train_pos = {u: set(self.train_mat[u].indices.tolist()) for u in range(self.n_users)}
        for uid in range(self.n_users):
            train_items = set(self.train.get(str(uid), []))
            if train_items != self.train_pos[uid]:
                raise ValueError(f'train.json and train_mat disagree for user {uid}')
            val_items, test_items = set(self.val.get(str(uid), [])), set(self.test.get(str(uid), []))
            if train_items & (val_items | test_items) or val_items & test_items:
                raise ValueError(f'Train/validation/test item overlap for user {uid}')
        self.items_retrieved = {int(u): list(map(int, row)) for u, row in load_pickle(cfg.RETRIEVED_PKL).items()}
        self.retrieved_nodes = {int(u): torch.as_tensor(row).long() for u, row in torch.load(
            cfg.RETRIEVED_NODES_PATH, map_location='cpu', weights_only=False).items()}
        expected = set(range(self.n_users))
        if set(self.items_retrieved) != expected or set(self.retrieved_nodes) != expected:
            raise ValueError('Candidate and retrieved-user files must cover all matrix users')
        for uid, items in self.items_retrieved.items():
            if len(set(items)) != len(items) or any(not 0 <= i < self.n_items for i in items):
                raise ValueError(f'Invalid candidate item IDs for user {uid}')
        self.graphs_dir = Path(cfg.GRAPHS_DIR)
        self._edges = {}

    def edge_index(self, uid):
        if uid not in self._edges:
            path = self.graphs_dir / f'{uid}.pt'
            if not path.is_file():
                raise FileNotFoundError(f'Missing personalized graph {path}; run make graphs-adaptive')
            graph = torch.load(path, map_location='cpu', weights_only=False)
            self._edges[uid] = graph['user', 'interacts', 'item'].edge_index
        return self._edges[uid]


def joint_svd(user_feat, item_feat, emb_dim):
    """Project centered joint features onto their top-d right singular vectors."""
    features = torch.cat([user_feat.float(), item_feat.float()], dim=0)
    if not 1 <= emb_dim <= min(features.shape):
        raise ValueError(f'GNN_EMB_DIM={emb_dim} exceeds the joint feature rank bound {min(features.shape)}')
    centered = features - features.mean(dim=0, keepdim=True)
    # Oversampled truncated SVD in the shared, centered semantic feature space.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.SEED)
        _, _, vectors = torch.pca_lowrank(centered, q=min(emb_dim + 16, *centered.shape),
                                         center=False, niter=4)
    projected = centered @ vectors[:, :emb_dim]
    return projected[:len(user_feat)], projected[len(user_feat):]


class AdeptRanker(nn.Module):
    """Shared embeddings with personalized graph evolution and contrastive views."""
    def __init__(self, n_users, n_items, user_feat, item_feat, emb_dim=128,
                 initialize=True):
        super().__init__()
        self.n_users, self.n_items = n_users, n_items
        self.user_emb = nn.Embedding(n_users, emb_dim)
        self.item_emb = nn.Embedding(n_items, emb_dim)
        if initialize:
            with torch.no_grad():
                users, items = joint_svd(user_feat, item_feat, emb_dim)
                self.user_emb.weight.copy_(users)
                self.item_emb.weight.copy_(items)
        self.alpha_a = nn.Parameter(torch.tensor(cfg.RDG_ALPHA_A_INIT))
        self.alpha_b = nn.Parameter(torch.tensor(cfg.RDG_ALPHA_B_INIT))

    def get_user_emb(self):
        return self.user_emb.weight

    def get_item_emb(self):
        return self.item_emb.weight

    def _adaptive_alpha(self, degree):
        return torch.sigmoid(self.alpha_a + self.alpha_b / degree.clamp(min=1).sqrt())

    @staticmethod
    def _bipartite_diffusion(users, items, src_u, src_i, weight):
        user_agg, item_agg = torch.zeros_like(users), torch.zeros_like(items)
        user_agg.index_add_(0, src_u, items[src_i] * weight.unsqueeze(1))
        item_agg.index_add_(0, src_i, users[src_u] * weight.unsqueeze(1))
        return user_agg, item_agg

    def _drop_edges(self, src_u, src_i, edge_weight, n_users, n_items):
        if self.training and cfg.GNN_EDGE_DROPOUT > 0 and len(src_u):
            spread = edge_weight.max() - edge_weight.min()
            norm = (edge_weight - edge_weight.min()) / spread if spread > 1e-8 else torch.ones_like(edge_weight)
            keep = torch.rand_like(edge_weight) < 1 - cfg.GNN_EDGE_DROPOUT * norm
            src_u, src_i = src_u[keep], src_i[keep]
            degree_u = torch.bincount(src_u, minlength=n_users).float().clamp(min=1)
            degree_i = torch.bincount(src_i, minlength=n_items).float().clamp(min=1)
            edge_weight = (degree_u[src_u] * degree_i[src_i]).rsqrt()
        return src_u, src_i, edge_weight

    def _lightgcn_evolution(self, users, items, src_u, src_i, edge_weight):
        """Standard LightGCN propagation for the w/o DualEvo ablation."""
        src_u, src_i, edge_weight = self._drop_edges(src_u, src_i, edge_weight, len(users), len(items))
        user_layers, item_layers = [users], [items]
        for _ in range(cfg.GNN_N_LAYERS):
            users, items = self._bipartite_diffusion(users, items, src_u, src_i, edge_weight)
            user_layers.append(users)
            item_layers.append(items)
        return torch.stack(user_layers).mean(0), torch.stack(item_layers).mean(0)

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
            users = users + cfg.RDG_DT * (bu - users + alpha_u * ru)
            items = items + cfg.RDG_DT * (bi - items + alpha_i * ri)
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
        views = None
        if cfg.USE_DUAL_EVO:
            users, items, bu, bi, ru, ri = self._rdg_evolution(user_x, item_x, local_u, local_i, weight, cfg.RDG_STEPS)
            views = (bu, bi, ru, ri)
        else:
            users, items = self._lightgcn_evolution(user_x, item_x, local_u, local_i, weight)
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
    return (1 - beta - gamma) * minmax(gnn) + beta * minmax(cf) + gamma * minmax(semantic)


def compute_recall_ndcg(ranked_list, gt_items, k):
    truth = set(gt_items)
    hits = [int(i in truth) for i in ranked_list[:k]]
    recall = sum(hits) / len(truth) if truth else 0.0
    dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(len(truth), k)))
    return recall, dcg / ideal if ideal else 0.0


@torch.no_grad()
def evaluate(model, data, split='test', ks=None):
    if split not in ('val', 'test'):
        raise ValueError('Evaluation split must be val or test')
    ks = ks or cfg.GNN_EVAL_K
    model.eval()
    dev = next(model.parameters()).device
    user_sem, item_sem = F.normalize(data.user_feat.to(dev), dim=1), F.normalize(data.item_feat.to(dev), dim=1)
    targets = data.val if split == 'val' else data.test
    sums = {name: 0.0 for k in ks for name in (f'R@{k}', f'N@{k}')}
    n_users, n_empty = 0, 0
    for uid_str, gt_items in tqdm(targets.items(), desc=f'Eval {split}'):
        if not gt_items:
            continue
        uid = int(uid_str)
        # Candidate definition is independent of ground truth. Seen training items
        # are excluded equally for every signal; no held-out item is injected.
        candidates = sorted(set(data.items_retrieved[uid]) - data.train_pos[uid])
        ranked = []
        if candidates:
            user, items = model.forward_subgraph(uid, data.edge_index(uid).to(dev))
            candidate_ids = torch.tensor(candidates, dtype=torch.long, device=dev)
            gnn = items[candidate_ids] @ user
            neighbors = data.retrieved_nodes[uid].cpu().numpy()
            neighbors = neighbors[neighbors != uid]  # Paper CF votes use Top_k(u), not the source.
            votes = np.asarray(data.train_mat[neighbors][:, candidates].sum(axis=0)).ravel()
            cf = torch.from_numpy(votes).to(dev)
            semantic = item_sem[candidate_ids] @ user_sem[uid]
            scores = fuse_scores(gnn, cf, semantic, cfg.GNN_CF_WEIGHT, cfg.GNN_SEM_WEIGHT)
            order = torch.argsort(scores, descending=True, stable=True).cpu().tolist()
            ranked = [candidates[i] for i in order[:max(ks)]]
        else:
            n_empty += 1
        for k in ks:
            recall, ndcg = compute_recall_ndcg(ranked, gt_items, k)
            sums[f'R@{k}'] += recall
            sums[f'N@{k}'] += ndcg
        n_users += 1  # Empty candidate sets remain in the denominator.
    if not n_users:
        raise ValueError(f'No users have {split} ground truth')
    return {**{name: value / n_users for name, value in sums.items()},
            'n_users': n_users, 'n_empty_candidates': n_empty}


def sample_negatives(uid, pos_items, candidate_items, n, n_items):
    pool = sorted(set(candidate_items) - set(pos_items))
    if len(pool) < n:
        pool = [i for i in range(n_items) if i not in pos_items]
    if not pool:
        return []  # Never substitute a positive when the catalog is exhausted.
    return random.sample(pool, min(n, len(pool)))


def train(model, data, optimizer, epoch=1, rank=0, world_size=1):
    model.train()
    dev = next(model.parameters()).device
    samples = []
    for uid_str, items in data.train.items():
        uid = int(uid_str)
        if items and len(data.train_pos[uid]) < data.n_items:
            for positive in items[-cfg.GNN_TRAIN_LAST_N_POSITIVES:]:
                samples.append((uid, int(positive)))
    if not samples:
        raise ValueError('No training users have both positives and available negatives')
    order = np.random.default_rng(cfg.GNN_SEED + epoch).permutation(len(samples))
    totals = np.zeros(4, dtype=np.float64)
    count = 0
    # Batch size counts ranking examples per rank. Explicit gradient collectives
    # support custom forward_subgraph and uneven last batches under torchrun.
    batch_size = cfg.GNN_BATCH_SIZE * world_size
    for start in tqdm(range(0, len(order), batch_size), desc=f'Ranker {epoch}', disable=rank != 0):
        optimizer.zero_grad(set_to_none=True)
        batch = order[start:start + batch_size][rank::world_size]
        for index in batch:
            uid, positive = samples[index]
            negatives = sample_negatives(uid, data.train_pos[uid], data.items_retrieved[uid], cfg.GNN_NEG_SAMPLES, data.n_items)
            user, pos, neg, views = model.forward_subgraph(uid, data.edge_index(uid).to(dev), (positive, negatives))
            ranking = ranking_softmax_loss(user, pos, neg, cfg.GNN_SOFTMAX_TEMP)
            contrastive = ranking * 0
            if views is not None and cfg.RDG_LAMBDA_CL:
                bu, bi, ru, ri = views
                contrastive = (info_nce_loss(bu, ru, cfg.RDG_TAU) + info_nce_loss(bi, ri, cfg.RDG_TAU)) * 0.5
            l2 = cfg.RDG_LAMBDA_L2 * (model.user_emb.weight[uid].square().sum() + model.item_emb.weight[positive].square().sum())
            loss = ranking + cfg.RDG_LAMBDA_CL * contrastive + l2
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss for user {uid}; check input features and RDG_DT')
            loss.backward()
            totals += [loss.item(), ranking.item(), contrastive.item(), l2.item()]
            count += 1
        if sync_gradients(model, len(batch), dev, world_size):
            optimizer.step()
    values = torch.tensor([*totals, count], device=dev, dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(values)
    values = values.cpu().numpy()
    return dict(zip(['loss', 'ranking', 'contrastive', 'l2'], (values[:4] / max(values[4], 1)).tolist()))


def checkpoint_path(kind='best'):
    model_tag = 'adept' if cfg.USE_DUAL_EVO else 'lightgcn'
    return Path(cfg.MODEL_STATES_DIR) / f'gnn_{kind}_{cfg.TAG}_{model_tag}.pth'


def load_model(data, path, dev=None):
    dev = dev or DEVICE
    payload = torch.load(path, map_location=dev, weights_only=False)
    if not isinstance(payload, dict) or 'config' not in payload or 'model_state_dict' not in payload:
        raise ValueError('Checkpoint must contain config and model_state_dict')
    # Evaluation must not silently use different evolution/fusion settings.
    saved = payload['config']
    for key in ('USE_DUAL_EVO', 'GNN_N_LAYERS', 'RDG_STEPS', 'RDG_DT', 'GNN_CF_WEIGHT', 'GNN_SEM_WEIGHT'):
        if saved.get(key) != getattr(cfg, key):
            raise ValueError(f'Checkpoint {key}={saved.get(key)} differs from active {getattr(cfg, key)}; use the training config')
    state = payload['model_state_dict']
    model = AdeptRanker(data.n_users, data.n_items, data.user_feat, data.item_feat,
                       state['user_emb.weight'].shape[1], initialize=False).to(dev)
    model.load_state_dict(state, strict=True)
    return model


def public_config():
    # An explicit allowlist excludes API credentials and unrelated environment values.
    names = ['SEED', 'GNN_SEED', 'DATASET_NAME', 'EXP_NAME', 'GNN_EMB_DIM', 'GNN_LR',
             'GNN_WEIGHT_DECAY', 'GNN_EPOCHS', 'GNN_BATCH_SIZE', 'GNN_NEG_SAMPLES',
             'GNN_TRAIN_LAST_N_POSITIVES', 'GNN_SOFTMAX_TEMP', 'GNN_EDGE_DROPOUT',
             'GNN_PATIENCE', 'GNN_COSINE_ETA_MIN', 'RDG_STEPS', 'RDG_DT', 'RDG_TAU',
             'RDG_LAMBDA_CL', 'RDG_LAMBDA_L2', 'GNN_CF_WEIGHT', 'GNN_SEM_WEIGHT',
             'ADAPTIVE_K_MIN', 'ADAPTIVE_K_MAX', 'ADAPTIVE_K_STEP', 'THETA', 'TAG',
             'USE_DUAL_EVO', 'GNN_N_LAYERS', 'FIXED_K_MEAN']
    return {name: getattr(cfg, name) for name in names}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    dev, rank, world = setup(cfg.GNN_SEED)
    data = AdeptDataset()
    model = AdeptRanker(data.n_users, data.n_items, data.user_feat, data.item_feat, cfg.GNN_EMB_DIM).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.GNN_LR, weight_decay=cfg.GNN_WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.GNN_EPOCHS, eta_min=cfg.GNN_COSINE_ETA_MIN)
    root = Path(cfg.MODEL_STATES_DIR)
    best, best_epoch, stale, start_epoch = float('-inf'), 0, 0, 1
    resuming = cfg.GNN_RESUME and cfg.GNN_RESUME not in ('0', 'false', 'no')
    if resuming:
        path = checkpoint_path('last') if cfg.GNN_RESUME == '1' else Path(cfg.GNN_RESUME)
        model = load_model(data, path, dev)
        state = torch.load(path, map_location=dev, weights_only=False)
        for name, value in public_config().items():
            if name != 'GNN_EPOCHS' and state['config'].get(name) != value:
                raise ValueError(f'Resume setting {name} differs from the saved configuration')
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.GNN_LR, weight_decay=cfg.GNN_WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.GNN_EPOCHS, eta_min=cfg.GNN_COSINE_ETA_MIN)
        optimizer.load_state_dict(state['optimizer_state_dict'])
        scheduler.load_state_dict(state['scheduler_state_dict'])
        start_epoch, best, best_epoch, stale = state['epoch'] + 1, state['best_val_recall'], state['best_epoch'], state['stale']
        if len(state['rng_states']) != world:
            raise ValueError('Resume requires the same process count as the saved run')
        rng = state['rng_states'][rank]
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        if dev.type == 'cuda' and rng['cuda'] is not None:
            torch.cuda.set_rng_state(rng['cuda'].cpu(), dev)
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        (root / 'run_config.json').write_text(json.dumps(public_config(), indent=2) + '\n')
        if not resuming:
            (root / f'history_{cfg.TAG}.jsonl').write_text('')
    set_initial_rank_seed = start_epoch == 1
    if set_initial_rank_seed:
        set_seed(cfg.GNN_SEED + rank)  # Independent sampling after identical initialization.
    stop = False
    for epoch in range(start_epoch, cfg.GNN_EPOCHS + 1):
        losses = train(model, data, optimizer, epoch, rank, world)
        scheduler.step()
        if rank == 0:
            metrics = None
            if epoch == 1 or epoch % cfg.VAL_EVERY_N_EPOCHS == 0 or epoch == cfg.GNN_EPOCHS:
                metrics = evaluate(model, data, 'val')
                score = metrics.get('R@10', metrics[f'R@{cfg.GNN_EVAL_K[0]}'])
                if score > best:
                    best, best_epoch, stale = score, epoch, 0
                    torch.save({'model_state_dict': model.state_dict(), 'config': public_config(), 'epoch': epoch}, checkpoint_path())
                else:
                    stale += 1
                stop = stale >= cfg.GNN_PATIENCE
            record = {'epoch': epoch, **losses, 'val': metrics}
            print(json.dumps(record))
            with (root / f'history_{cfg.TAG}.jsonl').open('a') as handle:
                handle.write(json.dumps(record) + '\n')
        stop = broadcast_object(stop, rank, world)
        rng = {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
               'cuda': torch.cuda.get_rng_state(dev) if dev.type == 'cuda' else None}
        rng_states = [None] * world
        if world > 1:
            dist.all_gather_object(rng_states, rng)
        else:
            rng_states[0] = rng
        if rank == 0:
            torch.save({'model_state_dict': model.state_dict(), 'config': public_config(),
                        'optimizer_state_dict': optimizer.state_dict(), 'scheduler_state_dict': scheduler.state_dict(),
                        'epoch': epoch, 'best_val_recall': best, 'best_epoch': best_epoch, 'stale': stale,
                        'rng_states': rng_states}, checkpoint_path('last'))
        if stop:
            break
    if rank == 0:
        model = load_model(data, checkpoint_path(), dev)
        metrics = evaluate(model, data, 'test')
        result = {'best_epoch': best_epoch, 'seed': cfg.GNN_SEED, **metrics}
        model_tag = 'adept' if cfg.USE_DUAL_EVO else 'lightgcn'
        (root / f'gnn_test_results_{cfg.TAG}_{model_tag}.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
