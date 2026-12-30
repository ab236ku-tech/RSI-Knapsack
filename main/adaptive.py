"""Training controller. Uses sampled subsets only, without access to the true front."""

import numpy as np


def observe(seq, temperature, target=0.60):
    # Different permutations of the same items count as a single subset.
    sets = np.sort(seq, axis=-1)
    lookup = np.lexsort(np.moveaxis(sets, 2, 0), axis=-1)
    ordered = np.take_along_axis(sets, lookup[..., None], axis=1)
    count = 1 + np.any(ordered[:, 1:] != ordered[:, :-1], axis=-1).sum(1)
    ratio = float(count.mean()) / seq.shape[1]
    next_t = float(np.clip(temperature * np.exp(0.55 * (target - ratio)), 0.65, 1.75))
    return dict(
        temperature=temperature,
        distinct=float(count.mean()),
        ratio=ratio,
        next_temperature=next_t,
    )
