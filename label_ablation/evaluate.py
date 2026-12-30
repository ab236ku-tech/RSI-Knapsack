"""Evaluate only frozen policies. Support classification never enters label selection."""

import time
from pathlib import Path

import numpy as np

from decoder import archive_indices, propose
from experiment import EvaluationSet, make_model, read_json, save_json, write_csv
from labels import HYBRID, LINEAR, MODEL, RULES, TCHE, run_name
from problem import hv, nondominated

BASE = Path(__file__).resolve().parent


def supported(front):
    """Intersect the intervals on p in [0,1] where each point beats all others.
    Ties count as supported. The input must be a unique nondominated front.
    """
    d = front[:, None, :].astype(np.float64) - front[None, :, :]
    a = d[:, :, 0] - d[:, :, 1]
    b = -d[:, :, 1]
    bounds = np.divide(b, a, out=np.zeros_like(b), where=a != 0)
    lo = np.where(a > 0, bounds, 0).max(1)
    hi = np.where(a < 0, bounds, 1).min(1)
    return (lo <= hi + 1e-12) & ~np.any((a == 0) & (b > 0), axis=1)


def measure(front, truth, mask, all_values):
    dist = np.linalg.norm(
        (truth[:, None] - front[None]) / np.maximum(1, truth.max(0)), axis=-1
    ).min(1)
    hits = dist == 0
    before = (truth[:, None] == all_values.reshape(-1, 2)[None]).all(-1).any(1)
    if np.any(hits & ~before):
        raise ValueError("Output not in proposals")
    return dict(
        igd=dist.mean(),
        hv_ratio=hv(front) / hv(truth),
        coverage_pct=100 * hits.mean(),
        nd_count=len(front),
        supported_count=int(mask.sum()),
        unsupported_count=int((~mask).sum()),
        supported_hits=int((hits & mask).sum()),
        unsupported_hits=int((hits & ~mask).sum()),
        unsupported_proposed=int((before & ~mask).sum()),
        unsupported_lost=int((before & ~hits & ~mask).sum()),
        unsupported_igd_part=dist[~mask].sum() / len(truth),
    )


def summarize_rows(rows):
    def pct(num, den):
        n = sum(r[den] for r in rows)
        return 100 * sum(r[num] for r in rows) / n if n else ""

    return dict(
        **{
            k: float(np.mean([r[k] for r in rows]))
            for k in (
                "igd",
                "hv_ratio",
                "coverage_pct",
                "nd_count",
                "unsupported_igd_part",
                "unsupported_lost",
            )
        },
        supported_hit_pct=pct("supported_hits", "supported_count"),
        unsupported_hit_pct=pct("unsupported_hits", "unsupported_count"),
        unsupported_before_pct=pct("unsupported_proposed", "unsupported_count"),
    )


def test_set(n, protocol):
    cfg = read_json(BASE / "config.json")
    cfg.update(test_seed=protocol["test_seed"], test_size=protocol["test_size"])
    return EvaluationSet(cfg, "test", n)


def evaluate(root, device):
    protocol = read_json(root / "protocol.json")
    seeds = protocol["seeds"]
    out = root / "results"
    out.mkdir()
    save_json(out / "evaluation.json", dict(protocol=protocol, device=device))
    records = []
    per_seed = []
    matrices = {}
    for n in (20, 50):
        ds = test_set(n, protocol)
        ds.save(out / f"instances_{n}.npz")
        masks = [supported(p) for p in ds.fronts]
        k = protocol["k"]
        for seed in seeds:
            saved = {}
            for rule in RULES:
                branch = root / run_name(rule, seed)
                cfg = read_json(branch / "config.json")
                if (
                    cfg["seed"] != seed
                    or cfg.get("label_rule", LINEAR) != rule
                    or cfg.get("groups", 1) != protocol["groups"]
                ):
                    raise ValueError("Mismatched run")
                model = make_model(cfg, device, branch / "final.pt")
                start = time.perf_counter()
                _, values = propose(
                    model,
                    ds.items,
                    ds.capacity,
                    ds.pref,
                    k,
                    tuple(protocol["schedule"][str(n)]),
                    protocol["draw_seed"] + n + seed,
                )
                sols = [
                    v.reshape(-1, 2)[archive_indices(v, len(ds.pref))] for v in values
                ]
                elapsed = time.perf_counter() - start
                saved[rule] = values
                for decoder, paths, outputs, batch, seconds in [
                    (
                        "Deterministic",
                        1,
                        [nondominated(x[:, 0]) for x in values],
                        values[:, :, 0],
                        "",
                    ),
                    ("ParetoArchive", k, sols, values, elapsed),
                ]:
                    tag = dict(
                        n=n,
                        model=MODEL,
                        label_rule=rule,
                        proposal_groups=protocol["groups"],
                        decoder=decoder,
                        k_per_preference=paths,
                        inference_temperature="staged" if paths > 1 else "none",
                        paths=paths * len(ds.pref),
                    )
                    metrics = [
                        measure(f, t, m, v)
                        for f, t, m, v in zip(
                            outputs, ds.fronts, masks, batch, strict=True
                        )
                    ]
                    records.extend(
                        dict(**tag, seed=seed, instance=i, **r)
                        for i, r in enumerate(metrics)
                    )
                    agg = summarize_rows(metrics)
                    per_seed.append(dict(**tag, seed=seed, **agg, seconds=seconds))
                    matrices.setdefault((n, decoder, rule), []).append(
                        [a["igd"] for a in metrics]
                    )
                    print(
                        f"{n} items  seed={seed}  {rule}  {decoder}  IGD={agg['igd']:.7f}  HV={agg['hv_ratio']:.7f}",
                        flush=True,
                    )
            np.savez_compressed(out / f"points_{n}_seed{seed}.npz", **saved)
    write_csv(out / "per_instance.csv", records)
    write_csv(out / "per_seed.csv", per_seed)
    summary = []
    paired = []
    rng = np.random.default_rng(72319)
    for n in (20, 50):
        ns, ni = len(seeds), protocol["test_size"]
        u = rng.multinomial(ns, [1 / ns] * ns, size=10000) / ns
        v = rng.multinomial(ni, [1 / ni] * ni, size=10000) / ni
        for decoder in ("Deterministic", "ParetoArchive"):
            for rule in RULES:
                subset = [
                    a
                    for a in per_seed
                    if (a["n"], a["decoder"], a["label_rule"]) == (n, decoder, rule)
                ]
                item = {
                    k: subset[0][k]
                    for k in (
                        "n",
                        "model",
                        "label_rule",
                        "proposal_groups",
                        "decoder",
                        "k_per_preference",
                        "inference_temperature",
                        "paths",
                    )
                }
                item.update(seeds=ns, instances=ni)
                for key in (
                    "igd",
                    "hv_ratio",
                    "coverage_pct",
                    "nd_count",
                    "supported_hit_pct",
                    "unsupported_hit_pct",
                    "unsupported_before_pct",
                    "unsupported_lost",
                    "unsupported_igd_part",
                    "seconds",
                ):
                    vals = [a[key] for a in subset if a[key] != ""]
                    item[key] = np.mean(vals) if vals else ""
                    if key == "igd":
                        item["igd_seed_sd"] = np.std(vals, ddof=1) if ns > 1 else ""
                summary.append(item)
            for rule, control in ((TCHE, LINEAR), (HYBRID, LINEAR), (HYBRID, TCHE)):
                ref = np.asarray(matrices[n, decoder, control])
                delta = ref - np.asarray(matrices[n, decoder, rule])
                lo, hi = np.quantile(
                    np.einsum("bs,si,bi->b", u, delta, v, optimize=True), [0.025, 0.975]
                )
                pct = 100 * delta.mean() / ref.mean() if ref.mean() else ""
                paired.append(
                    dict(
                        n=n,
                        decoder=decoder,
                        label_rule=rule,
                        baseline=control,
                        mean_igd_drop_pct=pct,
                        absolute_drop=delta.mean(),
                        lo=lo,
                        hi=hi,
                        seed_wins=int((delta.mean(1) > 0).sum()),
                    )
                )
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired.csv", paired)
    for r in paired:
        if r["decoder"] == "ParetoArchive":
            print(
                f"{r['n']} items  {r['label_rule']} vs {r['baseline']}  IGD drop (%) {r['mean_igd_drop_pct']}"
            )
