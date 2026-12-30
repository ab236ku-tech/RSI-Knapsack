"""Bounded multi-start decoding with a Pareto archive. No reference front is needed here."""

import numpy as np
import torch

from experiment import chunks, tensor_batch
from problem import nondominated, objectives


@torch.no_grad()
def propose(model, items, capacities, preferences, k, temperature, seed):
    """Return valid orders and objective vectors, with the deterministic path in slot zero."""
    model.eval()
    device = next(model.parameters()).device
    b, n, _ = items.shape
    temperatures = temperature if isinstance(temperature, tuple) else (temperature,)
    if k < 1 or min(temperatures) <= 0:
        raise ValueError("k and temperature must be positive")
    p = np.asarray(preferences, dtype=np.float32)
    m = len(p)
    generator = torch.Generator(device=device).manual_seed(seed) if k > 1 else None
    seq = []
    for sl in chunks(b * m, 128):
        ix = np.arange(b * m)[sl]
        ids = ix // m
        args = tensor_batch(
            items[ids], np.maximum(capacities[ids], 1), p[ix % m], device
        )
        actions = model.decode(
            *args, k=k, generator=generator, temperature=temperature, anchor=True
        )
        seq.append(actions.cpu().numpy())
    orders = np.concatenate(seq).reshape(b, m * k, n)
    orders[capacities == 0] = -1
    vals = objectives(items, capacities, orders)
    return orders.reshape(b, m, k, n), vals.reshape(b, m, k, 2)


def archive_indices(values, limit):
    """Keep distinct non-dominated pairs, pruning the smallest exclusive HV area first."""
    pts = values.reshape(-1, 2)
    uniq, idx = np.unique(pts, axis=0, return_index=True)
    front = nondominated(uniq)
    while len(front) > limit:
        width = np.diff(np.r_[0.0, front[:, 0]])
        height = -np.diff(np.r_[front[:, 1], 0.0])
        front = np.delete(front, (width * height).argmin(), axis=0)
    where = {tuple(u): i for u, i in zip(uniq, idx, strict=True)}
    return np.asarray([where[tuple(row)] for row in front])


def select(values, p):
    """Select one candidate per requested preference and separately keep up to m front points."""
    weights = np.stack([p, 1 - p], axis=1)
    top = (values * weights[:, None, :]).sum(2).argmax(1)
    return top, archive_indices(values, len(p))
