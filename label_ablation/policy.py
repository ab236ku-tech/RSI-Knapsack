"""Permutation-equivariant encoder and a masked attention pointer decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class Policy(nn.Module):
    def __init__(self, dim=64, heads=4, layers=3, capacity_head=False):
        super().__init__()
        self.embed = nn.Linear(5, dim)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    dim,
                    heads,
                    dim * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.key = nn.Linear(dim, dim, bias=False)
        self.query = nn.Sequential(
            nn.Linear(dim + 2, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.scale = math.sqrt(dim)
        # All old weights keep their initialization. No additional random draws.
        self.fit = nn.Parameter(torch.zeros(3)) if capacity_head else None

    def capacity_scores(self, scores, weight, remaining, valid):
        """Learn the effect of exact fit and guaranteed terminal moves.

        The lightest currently feasible item is a lower bound on the weight
        of ANY possible next item. A smaller residual capacity cannot be used.
        This sufficient test is intentionally conservative for a unique minimum.
        """
        if self.fit is None:
            return scores
        w = weight[:, None, :]
        slack = remaining[..., None] - w
        lightest = w.masked_fill(~valid, torch.iinfo(w.dtype).max).amin(
            -1, keepdim=True
        )
        terminal = (slack < lightest) & valid
        a, b, c = self.fit.unbind()
        return scores + a * (slack == 0) + b * terminal * slack + c * terminal

    def encode(self, x, pref):
        # All features are known before decisions. No positional embedding.
        w, a, b = x.float().unbind(-1)
        p = pref[:, None].expand_as(w)
        z = self.embed(
            torch.stack([w / 10, a / 20, b / 20, p, (p * a + (1 - p) * b) / 20], -1)
        )
        for block in self.blocks:
            z = block(z)
        z = self.norm(z)
        return self.key(z), z.mean(1)

    def logits(self, keys, context, pref, fraction):
        # fraction is (batch, number of trajectories OR number of decoding steps)
        state = torch.cat(
            (
                context[:, None].expand(-1, fraction.size(1), -1),
                pref[:, None, None].expand(-1, fraction.size(1), 1),
                fraction.unsqueeze(-1),
            ),
            dim=-1,
        )
        return torch.bmm(self.query(state), keys.transpose(1, 2)) / self.scale

    @torch.no_grad()
    def decode(self, x, cap, pref, k=1, generator=None, temperature=1.0, anchor=False):
        """K independent samples when generator is given, otherwise deterministic greedy."""
        keys, ctx = self.encode(x, pref)
        b, n, _ = x.shape
        weight = x[..., 0]
        remain = cap[:, None].expand(b, k).clone()
        available = torch.ones((b, k, n), device=x.device, dtype=torch.bool)
        seq = torch.full((b, k, n), -1, device=x.device, dtype=torch.long)
        for t in range(n):
            valid = available & (weight[:, None] <= remain[:, :, None])
            alive = valid.any(-1)
            if not alive.any():
                break
            s = self.logits(keys, ctx, pref, remain / cap[:, None])
            s = self.capacity_scores(s, weight, remain, valid)
            if generator is not None:
                if isinstance(temperature, tuple):
                    early, late, cutoff = temperature
                    temp = torch.where(remain[..., None] <= cutoff, late, early)
                else:
                    temp = temperature
                # Gumbel-max samples a categorical, including in a batch of masked rows.
                noise = torch.empty_like(s).exponential_(generator=generator)
                perturbed = s / temp - noise.clamp_min(1e-30).log()
                if anchor:
                    perturbed[:, 0] = s[:, 0]
                s = perturbed
            choice = s.masked_fill(~valid, -torch.inf).argmax(-1)
            seq[:, :, t] = torch.where(alive, choice, -1)
            remain -= weight.gather(1, choice) * alive
            available.scatter_(2, choice.unsqueeze(-1), False)
        return seq

    def loss(self, x, cap, pref, actions):
        """Teacher forcing with the same feasibility mask as decoding. Ignore padding."""
        keys, ctx = self.encode(x, pref)
        valid_token = actions >= 0
        ids = actions.clamp_min(0)
        pick = F.one_hot(ids, x.size(1)) * valid_token[..., None]
        used_before = pick.cumsum(1) - pick
        weights = x[..., 0]
        step_cost = weights.gather(1, ids) * valid_token
        remaining = cap[:, None] - (step_cost.cumsum(1) - step_cost)
        valid = (used_before == 0) & (weights[:, None] <= remaining[..., None])
        s = self.logits(keys, ctx, pref, remaining / cap[:, None])
        s = self.capacity_scores(s, weights, remaining, valid)
        scores = s.masked_fill(~valid, -torch.inf)[valid_token]
        return F.cross_entropy(scores, actions[valid_token])
