"""
Granularity controller: predicts an adaptive k_u in [k_min, k_max] per user.
Input  = user embedding + statistical features (interaction count, degree, ...).
Output = continuous scalar k_hat_u, rounded at inference time.
"""
import torch
import torch.nn as nn


class GranularityController(nn.Module):
    def __init__(self, emb_dim: int, n_stats: int = 2, hidden: int = 256,
                 k_min: int = 50, k_max: int = 3000):
        super().__init__()
        self.k_min = k_min
        self.k_max = k_max
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim + n_stats, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, user_emb: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            user_emb: (B, emb_dim) user embeddings
            stats:    (B, n_stats) statistical features (e.g. interaction count, degree)
        Returns:
            k_hat: (B,) continuous predicted k in [k_min, k_max]
        """
        x = torch.cat([user_emb, stats], dim=-1)
        raw = self.mlp(x).squeeze(-1)
        k_hat = self.k_min + (self.k_max - self.k_min) * torch.sigmoid(raw)
        return k_hat

    def predict_k(self, user_emb: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        """Inference: return the rounded k_u (LongTensor)."""
        with torch.no_grad():
            k_hat = self.forward(user_emb, stats)
            return k_hat.round().clamp(self.k_min, self.k_max).long()
