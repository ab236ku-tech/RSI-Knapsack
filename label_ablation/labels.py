"""Candidate-only feedback for a maximization problem. No reference solver."""

import numpy as np

MODEL = "RSI-Transformer-AdaptiveTemp-CapacityAware"
LINEAR = "WeightedSum"
TCHE = "WeightedTchebycheff"
HYBRID = "Hybrid"
RULES = (LINEAR, TCHE, HYBRID)


def run_name(rule, seed):
    return f"{rule}_seed{seed}"


def choose(values, pref, rule, alpha=0.5):
    """Maximize the score. In both new rules first mask dominated points.

    The original weighted baseline keeps its exact first-argmax convention.
    For new rules ties prefer larger weighted profit, then earlier trajectory.
    """
    v = np.asarray(values)
    p = np.asarray(pref)
    if (
        v.ndim != 3
        or v.shape[2] != 2
        or not v.shape[1]
        or p.shape != (len(v),)
        or not np.isfinite(v).all()
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or rule not in RULES
        or not 0 < alpha < 1
    ):
        raise ValueError(
            "Check candidate shapes, preferences, rule and hybrid coefficient"
        )
    weights = np.stack((p, 1 - p), axis=-1)[:, None, :]
    linear = (weights * v).sum(-1)
    reference = v.max(axis=1)
    gaps = (reference[:, None, :] - v) * weights
    maximum = gaps.max(-1)
    x = v[:, :, None, :]
    y = v[:, None, :, :]
    # dominated[b,j] iff another candidate i weakly improves both and strictly improves one.
    dominated = ((x >= y).all(-1) & (x > y).any(-1)).any(axis=1)
    original = linear.argmax(1)
    if rule == LINEAR:
        score = linear
        winner = original
    else:
        loss = maximum if rule == TCHE else alpha * maximum + (1 - alpha) * gaps.sum(-1)
        score = -loss
        best = np.where(dominated, -np.inf, score).max(axis=1, keepdims=True)
        eligible = (~dominated) & (score == best)
        winner = np.where(eligible, linear, -np.inf).argmax(axis=1)
    rows = np.arange(len(v))
    changed = (v[rows, winner] != v[rows, original]).any(-1)
    extra = dict(reference=reference, nondominated=~dominated, linear_winner=original)
    stats = dict(
        changed_vs_linear_pct=float(changed.mean() * 100),
        mean_linear_regret=float(
            (linear[rows, original] - linear[rows, winner]).mean()
        ),
        mean_max_gap=float(maximum[rows, winner].mean()),
        mean_nd_trajectories=float((~dominated).sum(1).mean()),
    )
    return score, winner, extra, stats


def proposal_preferences(p, groups):
    """The first group always uses the original training target preference."""
    if groups not in (1, 4):
        raise ValueError("Use one or four proposal groups")
    if groups == 1:
        return p[:, None]
    offsets = np.arange(4, dtype=np.float32) / 4
    return ((p[:, None] + offsets[None, :]) % 1).astype(np.float32)
