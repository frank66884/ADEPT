"""Graph-aware neural user retriever for ADEPT's coarse retrieval stage."""
import torch
from torch import nn
from torch.nn import functional as F


class NodeRetrieverModel(nn.Module):
    def __init__(self, embedding_dim, top_k=50):
        super().__init__()
        self.distance_encoding = nn.Embedding(3, 2)
        self.linear = nn.Linear(embedding_dim + 2, embedding_dim, bias=False)
        self.top_k = top_k

    def forward(self, node_embeddings, source_node_idx, distance_tensor,
                label_node_indices=(), return_full_ranking=False):
        distances = distance_tensor.to(node_embeddings.device).long()
        encodings = self.distance_encoding((distances - 1).clamp(0, 2))
        transformed = self.linear(torch.cat([node_embeddings, encodings], dim=1))
        query = node_embeddings[source_node_idx]
        scores = F.cosine_similarity(query.unsqueeze(0), transformed, dim=1)
        valid = torch.arange(len(scores), device=scores.device)
        valid = valid[valid != source_node_idx]
        ranking = valid[torch.argsort(scores[valid], descending=True, stable=True)]
        labels = torch.as_tensor(label_node_indices, dtype=torch.long, device=scores.device).reshape(-1)
        loss = self.compute_loss(query, labels, transformed)
        retrieved = torch.cat([ranking[:self.top_k], ranking.new_tensor([source_node_idx])]).unique()
        return (loss, retrieved, ranking) if return_full_ranking else (loss, retrieved)

    def compute_loss(self, query, labels, transformed):
        # Multi-positive inner-product objective with stable logsumexp.
        logits = transformed @ query
        if labels.numel() == 0:
            return logits.sum() * 0
        return (torch.logsumexp(logits, dim=0) - logits[labels]).sum()
