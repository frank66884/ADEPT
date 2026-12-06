#!/usr/bin/env python3
"""Check distributed accumulated gradients against an analytic global reference."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch import nn
import torch.distributed as dist
from runtime import setup, sync_gradients


def main():
    dev, rank, world = setup(42)
    x = torch.tensor([[1., 2.], [3., 1.], [2., -1.], [0., 4.], [-1., 2.]], device=dev)
    y = torch.tensor([1., -2., 3., .5, -1.], device=dev)
    for count in (5, 1):  # The second case leaves rank one with no examples.
        model = nn.Linear(2, 1, bias=False).to(dev)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[.25, -.5]], device=dev))
        before = model.weight.detach().clone()
        xs, ys = x[:count], y[:count]
        expected_grad = (2 * xs.T @ (xs @ before.squeeze(0) - ys) / count).unsqueeze(0)
        indices = list(range(count))[rank::world]
        optimizer = torch.optim.SGD(model.parameters(), lr=.1)
        optimizer.zero_grad(set_to_none=True)
        if indices:
            loss = ((model(xs[indices]).squeeze(-1) - ys[indices]) ** 2).sum()
            loss.backward()
        global_count = sync_gradients(model, len(indices), dev, world)
        assert global_count == count
        torch.testing.assert_close(model.weight.grad, expected_grad)
        optimizer.step()
        torch.testing.assert_close(model.weight, before - .1 * expected_grad)
    if rank == 0:
        print('Distributed gradient equivalence passed, including empty-rank batch')
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
