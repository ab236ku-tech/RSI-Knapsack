"""Recompute feedback and decisions. Optional --replay re-samples without gradients."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from adaptive import observe
from experiment import EvaluationSet, make_model, read_json, setup
from labels import choose, proposal_preferences
from problem import instances, objectives, rng_for
from train import check, generate


def verify(run, replay=False):
    cfg = read_json(run / "config.json")
    check(cfg)
    runtime = read_json(run / "runtime.json")
    device = setup(runtime["device"] if replay else "cpu", runtime["threads"])
    seed = cfg["seed"]
    val = EvaluationSet(cfg, "val", cfg["selection_n"])
    src = run / "M0.pt"
    initial = np.load(run / "M0_val.npy")
    if replay:
        np.testing.assert_array_equal(
            initial, val.evaluate(make_model(cfg, device, src))[2]
        )
    best = val.summarize(initial)[0]
    active, temp = 0, cfg["temperature"]
    for r in range(1, cfg["rounds"] + 1):
        rd = run / f"r{r:02d}"
        rec = read_json(rd / "decision.json")
        if (
            rec["parent"],
            rec["teacher"],
            rec["round"],
            rec["seed"],
            rec["label_rule"],
        ) != (active, active, r, seed, cfg["label_rule"]):
            raise ValueError(f"Incorrect lineage in {rd}")
        x, c = instances(cfg["n"], cfg["train_size"], seed, 1, r)
        p = rng_for(seed, 2, r).random(len(c), dtype=np.float32)
        with np.load(rd / "samples.npz") as z:
            seq = z["actions"]
            if seq.shape != (len(c), cfg["samples"], cfg["n"]):
                raise ValueError("Wrong number of trajectories")
            v = objectives(x, c, seq)
            score, w, extra, stats = choose(
                v, p, cfg["label_rule"], cfg["hybrid_alpha"]
            )
            for key, a in dict(
                items=x,
                capacity=c,
                pref=p,
                values=v,
                proposal_pref=proposal_preferences(p, cfg["groups"]),
                winner=w,
                target=seq[np.arange(len(c)), w],
                scores=score,
                **extra,
            ).items():
                np.testing.assert_array_equal(z[key], a)
        stats.update(observe(seq, temp))
        stats.update(
            candidate_count=len(c) * cfg["samples"],
            label_count=len(c),
            steps=cfg["epochs"] * ((len(c) + cfg["batch"] - 1) // cfg["batch"]),
        )
        for k, value in stats.items():
            np.testing.assert_allclose(rec[k], value, rtol=0, atol=1e-10)
        points = np.load(rd / "val_points.npy")
        if replay:
            with TemporaryDirectory() as folder:
                tmp = Path(folder) / "sample.npz"
                generate(
                    make_model(cfg, device, src),
                    dict(cfg, temperature=temp),
                    seed,
                    r,
                    tmp,
                )
                with np.load(tmp) as z:
                    np.testing.assert_array_equal(z["actions"], seq)
            model = make_model(cfg, device, rd / "candidate.pt")
            np.testing.assert_array_equal(points, val.evaluate(model)[2])
        candidate = val.summarize(points)[0]
        if candidate["hv_ratio"] > best["hv_ratio"] + 1e-10:
            active, best, src = r, candidate, rd / "candidate.pt"
        if (rec["active"], rec["accepted"]) != (active, int(active == r)):
            raise ValueError(f"Incorrect decision in {rd}")
        for prefix, metrics in [("active_", best), ("candidate_", candidate)]:
            for k, v in metrics.items():
                np.testing.assert_allclose(rec[prefix + k], v, rtol=0, atol=1e-9)
        temp = stats["next_temperature"]
        fit = torch.load(src, map_location="cpu", weights_only=True)["fit"]
        np.testing.assert_allclose(
            fit.numpy(),
            [rec[k] for k in ("exact_fit", "terminal_slack", "terminal_bias")],
        )
    torch.testing.assert_close(
        *[
            torch.load(f, map_location="cpu", weights_only=True)
            for f in (src, run / "final.pt")
        ],
        rtol=0,
        atol=0,
    )
    print("Verified", run.name, "retained round", active, "replay", replay, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    verify(args.run, args.replay)
