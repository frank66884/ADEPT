"""Coverage labels and adaptive granularity prediction (Eqs. 2–5)."""
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import cointeraction_users, user_stats


def best_k(ranking, positives, k_min, k_max, k_step, theta):
    if not (1 <= k_min <= k_max and k_step > 0 and 0 <= theta <= 1):
        raise ValueError('Invalid coverage grid or threshold')
    grid = list(range(k_min, k_max + 1, k_step))
    if grid[-1] != k_max:
        grid.append(k_max)
    if theta == 0:
        return k_min
    if not len(positives):
        return k_max  # Undefined denominator: use the declared fallback.
    hits = np.isin(np.asarray(ranking), positives).cumsum()
    for k in grid:
        covered = hits[min(k, len(hits)) - 1] if len(hits) else 0
        if covered / len(positives) >= theta:
            return k
    return k_max


def coverage_labels(matrix, rankings, *, k_min, k_max, k_step, theta=0.7):
    """Only users with training interactions supervise the controller."""
    if k_max > matrix.shape[0] - 1:
        raise ValueError('k_max cannot exceed the number of other users')
    inverse = matrix.T.tocsr()
    return {uid: best_k(r.numpy(), cointeraction_users(matrix, uid, inverse),
                        k_min, k_max, k_step, theta)
            for uid, r in rankings.items() if matrix[uid].nnz}


class GranularityController(nn.Module):
    def __init__(self, emb_dim: int, *, k_min: int, k_max: int, hidden: int = 256):
        super().__init__()
        if not 1 <= k_min <= k_max or hidden < 2:
            raise ValueError('Invalid granularity bounds or hidden dimension')
        self.register_buffer('stats_mean', torch.zeros(1, 2))
        self.register_buffer('stats_std', torch.ones(1, 2))
        self.k_min = k_min
        self.k_max = k_max
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim + 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, user_emb: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            user_emb: (B, emb_dim) user embeddings
            stats:    (B, 2) raw training interaction and co-interaction counts
        Returns:
            k_hat: (B,) continuous predicted k in [k_min, k_max]
        """
        stats = (stats - self.stats_mean) / self.stats_std
        x = torch.cat([user_emb, stats], dim=-1)
        raw = self.mlp(x).squeeze(-1)
        k_hat = self.k_min + (self.k_max - self.k_min) * torch.sigmoid(raw)
        return k_hat

    def predict_k(self, user_emb: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """Inference: return the rounded k_u (LongTensor)."""
        with torch.no_grad():
            k_hat = self.forward(user_emb, stats)
            return k_hat.round().clamp(self.k_min, self.k_max).long()


def train_controller(matrix, user_emb, labels, *, k_min, k_max, hidden=256,
                     epochs=50, lr=3e-4, batch_size=512):
    """Fit normalization and the MLP on labeled training users."""
    if min(epochs, batch_size) < 1 or lr <= 0:
        raise ValueError('epochs, batch_size and lr must be positive')
    if not labels or any(not 0 <= u < matrix.shape[0] or matrix[u].nnz == 0 for u in labels):
        raise ValueError('Controller labels must refer to users with training interactions')
    if any(not k_min <= k <= k_max for k in labels.values()):
        raise ValueError('Coverage labels fall outside the controller range; regenerate labels')
    dev = user_emb.device
    uids = torch.tensor(sorted(labels), dtype=torch.long, device=dev)
    stats = torch.from_numpy(user_stats(matrix)).to(dev)[uids]
    features = user_emb.detach()[uids]
    targets = torch.tensor([labels[u] for u in sorted(labels)], dtype=torch.float32, device=dev)
    model = GranularityController(user_emb.shape[1], k_min=k_min, k_max=k_max, hidden=hidden).to(dev)
    model.stats_mean.copy_(stats.mean(dim=0, keepdim=True))
    model.stats_std.copy_(stats.std(dim=0, keepdim=True, unbiased=False).clamp(min=1e-6))
    loader = DataLoader(TensorDataset(features, stats, targets), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss, best_state = float('inf'), None
    for _ in range(epochs):
        model.train()
        for emb, counts, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(emb, counts), target)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.mse_loss(model(features, stats), targets).item()
        if loss < best_loss:
            best_loss = loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is None:
        raise FloatingPointError('No finite controller loss')
    model.load_state_dict(best_state)
    return model
