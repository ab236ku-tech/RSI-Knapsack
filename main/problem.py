"""Positive-integer two-objective, one-capacity knapsack. Both profits are maximized."""

import numpy as np


def rng_for(*keys):
    """Independent, reproducible streams. Do not rely on the order of experiment arms."""
    return np.random.default_rng(np.random.SeedSequence(keys))


def instances(n, count, *keys):
    rng = rng_for(*keys)
    items = rng.integers([1, 1, 1], [11, 21, 21], size=(count, n, 3), dtype=np.int64)
    # Single constraint; always allow at least the lightest item.
    cap = np.maximum(items[:, :, 0].sum(1) // 2, items[:, :, 0].min(1))
    return items, cap


def objectives(items, capacity, actions):
    """Validate [instances,K,n] sequences padded only at the end with -1."""
    b, n, _ = items.shape
    if actions.ndim != 3 or actions.shape[0] != b or actions.shape[2] != n:
        raise ValueError("Expected actions of shape (batch,K,n)")
    if not np.issubdtype(actions.dtype, np.integer):
        raise ValueError("Item indices must be integers")
    if np.any((actions < -1) | (actions >= n)) or np.any(
        np.diff((actions >= 0).astype(int), axis=2) > 0
    ):
        raise ValueError("Index out of range or non-trailing padding")
    order = np.sort(actions, axis=2)
    if np.any((order[:, :, 1:] >= 0) & (np.diff(order, axis=2) == 0)):
        raise ValueError("An item was selected twice")
    picked = items[np.arange(b)[:, None, None], np.maximum(actions, 0)]
    totals = (picked * (actions[..., None] >= 0)).sum(axis=2)
    if (totals[:, :, 0] > capacity[:, None]).any():
        raise ValueError("Capacity exceeded")
    return totals[:, :, 1:]


def rewards(items, values, pref, scalar):
    """Training feedback only. No DP solutions or other oracle labels."""
    weights = np.stack((pref, 1 - pref), axis=-1)[:, None, :]
    if scalar == "weighted":
        return (weights * values).sum(axis=-1)
    raise ValueError(scalar)


def nondominated(points):
    """Unique maximization front, sorted in increasing first objective."""
    pts = np.asarray(points)
    s = pts[np.lexsort((-pts[:, 1], -pts[:, 0]))]
    before = np.r_[-np.inf, np.maximum.accumulate(s[:, 1])[:-1]]
    return s[s[:, 1] > before][::-1].copy()


def exact_front(items, capacity):
    """DP[weight, profit1] = largest profit2 at these *exact* totals."""
    c = int(capacity)
    limit = int(items[:, 1].sum())
    dp = np.full((c + 1, limit + 1), -(10**8), dtype=np.int32)
    dp[0, 0] = 0
    last_w = last_p = 0
    for w, a, b in items.tolist():
        if w > c:
            continue
        rows, cols = min(c - w, last_w) + 1, last_p + 1
        # Addition materializes the old states before the overlapping update.
        added = dp[:rows, :cols] + b
        dest = dp[w : w + rows, a : a + cols]
        np.maximum(dest, added, out=dest)
        last_w, last_p = min(c, last_w + w), last_p + a
    best = dp.max(0)
    idx = np.flatnonzero(best >= 0)
    return nondominated(np.column_stack([idx, best[idx]]))


def hv(front):
    """Area of maximization rectangles at reference (0,0), for a sorted front."""
    return float(np.diff(np.r_[0.0, front[:, 0]]) @ front[:, 1])


def metrics(points, true_front, preferences):
    """Per-instance metrics. IGD uses Euclidean distance scaled by each true ideal."""
    front = nondominated(points)
    scale = np.maximum(1, true_front.max(0))
    d = (true_front[:, None, :] - front[None, :, :]) / scale
    igd = np.linalg.norm(d, axis=-1).min(1).mean()
    w = np.column_stack([preferences, 1 - preferences])
    opt = (true_front @ w.T).max(0)
    actual = (points * w).sum(1)  # only the solution returned for this preference
    area, reference = hv(front), hv(true_front)
    if area > reference + 1e-7 or np.any(actual > opt + 1e-6):
        raise ValueError("Solution exceeded the exact reference, check feasibility")
    return dict(
        hv_ratio=area / reference,
        hv=area,
        exact_hv=reference,
        igd=igd,
        gap_pct=100 * np.mean((opt - actual) / opt),
        nd_count=len(front),
    )


def greedy(items, capacity, preferences):
    w = np.column_stack([preferences, 1 - preferences])
    score = (w @ items[:, 1:].T) / items[:, 0]
    out = np.zeros((len(w), 2), dtype=int)
    for j, order in enumerate(np.argsort(-score, axis=1, kind="stable")):
        remaining = capacity
        for i in order:
            if items[i, 0] <= remaining:
                remaining -= items[i, 0]
                out[j] += items[i, 1:]
    return out
