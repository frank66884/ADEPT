"""Fit the [256,128] granularity MLP to training-only coverage labels."""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import para as cfg
from data_utils import load_features, load_pickle, load_train_matrix, user_stats
from granularity_controller import GranularityController
from runtime import device, set_seed


def load_user_stats(data_dir, dataset_dir):
    return user_stats(load_train_matrix(Path(data_dir) / dataset_dir))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--k-min', type=int, default=cfg.ADAPTIVE_K_MIN)
    parser.add_argument('--k-max', type=int, default=cfg.ADAPTIVE_K_MAX)
    parser.add_argument('--hidden', type=int, default=256)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.hidden) < 1 or args.lr <= 0:
        parser.error('epochs, batch size, hidden size and learning rate must be positive')
    set_seed(cfg.SEED)
    base = Path(cfg.DATA_DIR) / cfg.DATASET_DIR
    matrix = load_train_matrix(base)
    user_emb, _ = load_features(base, matrix.shape)
    labels = {int(u): int(k) for u, k in load_pickle(Path(cfg.MODEL_STATES_DIR) / 'user_to_best_k.pkl').items()}
    if not labels or any(not 0 <= u < matrix.shape[0] or matrix[u].nnz == 0 for u in labels):
        raise ValueError('Controller labels must refer to users with training interactions')
    if any(not args.k_min <= k <= args.k_max for k in labels.values()):
        raise ValueError('Coverage labels fall outside the controller range; regenerate labels')
    uids = torch.tensor(sorted(labels), dtype=torch.long)
    stats = torch.from_numpy(user_stats(matrix))
    # Fit z-score normalization on labeled training users only; reuse at inference.
    mean = stats[uids].mean(dim=0, keepdim=True)
    std = stats[uids].std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-6)
    targets = torch.tensor([labels[int(u)] for u in uids], dtype=torch.float32)
    loader = DataLoader(TensorDataset(user_emb[uids], (stats[uids] - mean) / std, targets),
                        batch_size=args.batch_size, shuffle=True)
    dev = device()
    model = GranularityController(user_emb.shape[1], 2, args.hidden, args.k_min, args.k_max).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_loss, best_state = float('inf'), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for emb, features, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(emb.to(dev), features.to(dev)), target.to(dev))
            loss.backward()
            optimizer.step()
        # Evaluate the state being saved (rather than loss measured before updates).
        model.eval()
        with torch.no_grad():
            loss = nn.functional.mse_loss(model(user_emb[uids].to(dev), ((stats[uids] - mean) / std).to(dev)), targets.to(dev)).item()
        if loss < best_loss:
            best_loss = loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0:
            print(f'Controller {epoch}/{args.epochs}: MSE={loss:.3f}')
    path = Path(cfg.MODEL_STATES_DIR) / 'granularity_controller.pth'
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': best_state, 'stats_mean': mean, 'stats_std': std,
                'emb_dim': user_emb.shape[1], 'n_stats': 2, 'hidden': args.hidden,
                'k_min': args.k_min, 'k_max': args.k_max, 'training_uids': uids,
                'seed': cfg.SEED, 'epochs': args.epochs, 'lr': args.lr}, path)
    print(f'Saved {path}; MSE={best_loss:.3f}')


if __name__ == '__main__':
    main()
