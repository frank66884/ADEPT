"""Train the neural user retriever and export rankings on the training graph."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tqdm import tqdm

import para as cfg
from data_utils import load_features, load_split, load_train_matrix
from model import NodeRetrieverModel
from runtime import broadcast_object, device as default_device, setup, sync_gradients


class Trainer:
    def __init__(self, device=None):
        self.device = device or default_device()
        self.base = Path(cfg.DATA_DIR) / cfg.DATASET_DIR
        self.matrix = load_train_matrix(self.base)
        self.inverse = self.matrix.T.tocsr()
        self.n_users, self.n_items = self.matrix.shape
        self.features, _ = load_features(self.base, self.matrix.shape)
        self.features = self.features.to(self.device)
        self.train_data = load_split(self.base, 'train', self.matrix.shape)
        self.val_data = load_split(self.base, 'val', self.matrix.shape)
        self.top_k = cfg.TOP_K
        self.model = NodeRetrieverModel(self.features.shape[1], self.top_k).to(self.device)
        self.save_dir = Path(cfg.MODEL_STATES_DIR)
        self.checkpoint = self.save_dir / f'best_model_state_{self.top_k}.pth'

    def distances(self, uid, heldout_item=None):
        # User-hop distances 1, 2, >2, computed only on the training graph.
        first_items = self.matrix[uid].indices
        if heldout_item is not None:
            first_items = first_items[first_items != heldout_item]
        first = np.unique(self.inverse[first_items].indices)
        first = first[first != uid]
        second_items = np.unique(self.matrix[first].indices)
        second = np.unique(self.inverse[second_items].indices)
        distance = np.full(self.n_users, cfg.MAX_DISTANCE, dtype=np.int64)
        distance[second] = 2
        distance[first] = 1
        distance[uid] = cfg.MAX_DISTANCE
        return torch.from_numpy(distance).to(self.device)

    def target_users(self, uid, target):
        users = self.inverse[target].indices
        return users[users != uid].copy()

    @torch.no_grad()
    def evaluate(self, split='val'):
        self.model.eval()
        targets = self.val_data if split == 'val' else load_split(self.base, 'test', self.matrix.shape)
        hits, losses = [], []
        for uid_str, items in targets.items():
            uid = int(uid_str)
            if not items:
                continue
            labels = self.target_users(uid, items[-1])
            if not len(labels):
                continue  # Retriever supervision is unavailable for this target item.
            loss, _, ranking = self.model(self.features, uid, self.distances(uid), labels, True)
            hits.append(float(np.isin(ranking[:self.top_k].cpu().numpy(), labels).any()))
            losses.append(loss.item())
        if not hits:
            raise ValueError(f'No {split} retriever targets have training-set neighbors')
        return float(np.mean(losses)), float(np.mean(hits))

    def train(self, rank=0, world=1):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.RETRIEVER_LR)
        samples = []
        for uid_str, items in self.train_data.items():
            uid = int(uid_str)
            if items:
                labels = self.target_users(uid, items[-1])
                if len(labels):
                    samples.append((uid, items[-1], labels))
        if not samples:
            raise ValueError('No training users share a target item with another training user')
        best = float('-inf')
        if rank == 0:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(1, cfg.RETRIEVER_EPOCHS + 1):
            self.model.train()
            order = np.random.default_rng(cfg.SEED + epoch).permutation(len(samples))
            local_loss, local_count = 0.0, 0
            batch_size = cfg.RETRIEVER_ACCUM_STEPS * world
            for start in tqdm(range(0, len(order), batch_size), desc=f'Retriever {epoch}', disable=rank != 0):
                optimizer.zero_grad(set_to_none=True)
                batch = order[start:start + batch_size][rank::world]
                for idx in batch:
                    uid, target, labels = samples[idx]
                    loss, _ = self.model(self.features, uid, self.distances(uid, target), labels)
                    loss.backward()
                    local_loss += loss.item()
                    local_count += 1
                if sync_gradients(self.model, len(batch), self.device, world):
                    optimizer.step()
            if rank == 0:
                val_loss, recall = self.evaluate()
                if recall > best:
                    best = recall
                    torch.save({k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}, self.checkpoint)
                print(f'Retriever epoch {epoch}: train_loss={local_loss/max(local_count, 1):.4f} val_loss={val_loss:.4f} val_recall={recall:.4f}')
            # All ranks wait for rank 0 validation before the next gradient collective.
            broadcast_object(best, rank, world)

    @torch.no_grad()
    def retrieve(self):
        self.model.load_state_dict(torch.load(self.checkpoint, map_location=self.device, weights_only=False))
        self.model.eval()
        rankings, retrieved = {}, {}
        for uid in tqdm(range(self.n_users), desc='Export full user rankings'):
            _, nodes, ranking = self.model(self.features, uid, self.distances(uid), (), True)
            rankings[uid], retrieved[uid] = ranking.cpu(), nodes.cpu()
        torch.save(rankings, self.save_dir / 'train_full_rankings.pth')
        torch.save(retrieved, self.save_dir / f'retrieved_nodes_{self.top_k}_all.pth')
        print(f'Wrote full rankings for {len(rankings)} users to {self.save_dir}')
        return retrieved

    def test(self):
        self.model.load_state_dict(torch.load(self.checkpoint, map_location=self.device, weights_only=False))
        return self.evaluate('test')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['train', 'retrieve', 'test'], default='train')
    args = parser.parse_args()
    dev, rank, world = setup(cfg.SEED)
    trainer = Trainer(dev)
    if args.stage == 'train':
        trainer.train(rank, world)
    if rank == 0:
        if args.stage in ('train', 'retrieve'):
            trainer.retrieve()
        else:
            loss, recall = trainer.test()
            print(json.dumps({'test_loss': loss, 'test_recall': recall}, indent=2))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
