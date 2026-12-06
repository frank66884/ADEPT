"""Reproducible CPU/CUDA execution and synchronous gradient accumulation."""
import os
import random
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device():
    return torch.device('cuda', int(os.getenv('LOCAL_RANK', '0'))) if torch.cuda.is_available() else torch.device('cpu')


def setup(seed):
    dev = device()
    if dev.type == 'cuda':
        torch.cuda.set_device(dev)
    world = int(os.getenv('WORLD_SIZE', '1'))
    if world > 1:
        dist.init_process_group('nccl' if dev.type == 'cuda' else 'gloo', timeout=timedelta(hours=4))
    set_seed(seed)  # Identical initialization on every rank.
    return dev, dist.get_rank() if world > 1 else 0, world


def sync_gradients(model, local_count, dev, world):
    """All ranks call once per global batch, including ranks with no samples.

    Losses are summed locally, gradients are summed globally, then divided by the
    actual number of valid examples. This also handles uneven final batches.
    """
    count = torch.tensor(float(local_count), device=dev)
    if world > 1:
        dist.all_reduce(count)
    for param in model.parameters():
        if param.grad is None:
            param.grad = torch.zeros_like(param)
        if world > 1:
            dist.all_reduce(param.grad)
        param.grad.div_(count.clamp(min=1))
    return int(count.item())


def broadcast_object(value, rank, world):
    if world == 1:
        return value
    values = [value if rank == 0 else None]
    dist.broadcast_object_list(values, src=0)
    return values[0]
