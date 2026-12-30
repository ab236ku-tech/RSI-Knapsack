"""Post-training audit of selected trajectories."""

import numpy as np


def label_quality(data):
    """Exact scalar optimum for each training preference, computed after training."""
    x, c, p = data["items"], data["capacity"], data["pref"].astype(np.float64)
    dp = np.zeros((len(c), int(c.max()) + 1))
    capacities = np.arange(dp.shape[1])[None, :]
    rows = np.arange(len(c))
    for i in range(x.shape[1]):
        rem = capacities - x[:, i, :1]
        utility = p * x[:, i, 1] + (1 - p) * x[:, i, 2]
        dp = np.maximum(
            dp,
            np.where(
                rem >= 0, dp[rows[:, None], rem.clip(min=0)] + utility[:, None], -np.inf
            ),
        )
    optimum = dp[rows, c]
    win = data["values"][rows, data["winner"]]
    delta = optimum - p * win[:, 0] - (1 - p) * win[:, 1]
    if np.any(delta < -1e-7) or np.any(optimum <= 0):
        raise ValueError("Invalid label or optimum")
    return dict(
        label_gap_pct=float(100 * np.mean(delta.clip(min=0) / optimum)),
        label_optimal_pct=float(100 * np.mean(np.abs(delta) < 1e-8)),
    )
