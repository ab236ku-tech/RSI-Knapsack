"""Check teacher provenance, feasible labels, accepted checkpoints and rollbacks."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from adaptive import observe
from experiment import EvaluationSet, make_model, read_json, setup
from names import ADAPTIVE, CAPACITY, canonical
from problem import instances, objectives, rewards, rng_for
from train import BASE, generate


def verify(run, replay=False):
    cfg = read_json(run / "config.json")
    runtime = read_json(run / "runtime.json")
    device = setup(runtime["device"] if replay else "cpu", runtime["threads"])
    seed = cfg["seed"]
    val = EvaluationSet(cfg, "val", cfg["selection_n"])
    init = run / "M0.pt"
    baseline = val.summarize(np.load(run / "M0_val.npy"))[0]["hv_ratio"]
    if replay:
        np.testing.assert_array_equal(
            val.evaluate(make_model(cfg, device, init))[2], np.load(run / "M0_val.npy")
        )
    for sub in [run, run / "FixedTeacher20"]:
        if not sub.is_dir():
            continue
        adaptive = (
            cfg["adaptive"]
            if "arm" in cfg
            else canonical(cfg.get("mode")) in (ADAPTIVE, CAPACITY) and sub == run
        )
        frozen = cfg.get("frozen", False) or sub != run
        temperature = cfg["temperature"]
        active, score, src, total = 0, baseline, init, 0
        for r in range(1, cfg["rounds"] + 1):
            rd = sub / f"r{r:02d}"
            rec = read_json(rd / "decision.json")
            teacher = 0 if frozen else active
            if (rec["parent"], rec["teacher"], rec["round"]) != (active, teacher, r):
                raise ValueError(f"Incorrect model lineage in {rd}")
            x, c = instances(cfg["n"], cfg["train_size"], seed, 1, r)
            p = rng_for(seed, 2, r).random(len(c), dtype=np.float32)
            with np.load(rd / "samples.npz") as z:
                seq = z["actions"]
                if seq.shape != (len(c), cfg["samples"], cfg["n"]):
                    raise ValueError("Wrong sampling budget")
                v = objectives(x, c, seq)
                utility = rewards(x, v, p, cfg["scalar"])
                ix = utility.argmax(1)
                for key, data in dict(
                    items=x,
                    capacity=c,
                    pref=p,
                    values=v,
                    winner=ix,
                    target=seq[np.arange(len(c)), ix],
                ).items():
                    np.testing.assert_array_equal(z[key], data)
                np.testing.assert_allclose(z["scores"], utility)
                total += seq.shape[0] * seq.shape[1]
            actual_t = temperature
            if adaptive:
                feedback = observe(seq, temperature, cfg.get("target", 0.60))
                for key, value in feedback.items():
                    np.testing.assert_allclose(rec[key], value, rtol=0, atol=1e-10)
                temperature = feedback["next_temperature"]
            pts = np.load(rd / "val_points.npy")
            if replay:
                model = make_model(cfg, device, init if frozen else src)
                with TemporaryDirectory() as folder:
                    tmp = Path(folder) / "sample.npz"
                    generate(model, dict(cfg, temperature=actual_t), seed, r, tmp)
                    with np.load(tmp) as generated:
                        np.testing.assert_array_equal(seq, generated["actions"])
                np.testing.assert_array_equal(
                    pts, val.evaluate(make_model(cfg, device, rd / "candidate.pt"))[2]
                )
            estimate = val.summarize(pts)[0]["hv_ratio"]
            if not cfg.get("rollback", True) or estimate > score + 1e-10:
                active, score, src = r, estimate, rd / "candidate.pt"
            if (rec["active"], rec["accepted"]) != (active, int(active == r)):
                raise ValueError(f"Incorrect acceptance in {rd}")
            np.testing.assert_allclose(
                [rec["candidate_hv_ratio"], rec["active_hv_ratio"]],
                [estimate, score],
                rtol=0,
                atol=1e-10,
            )
        torch.testing.assert_close(
            *[
                torch.load(f, map_location="cpu", weights_only=True)
                for f in (src, sub / "final.pt")
            ],
            atol=0,
            rtol=0,
        )
        print(
            "Verified",
            sub.name,
            "candidates",
            total,
            "final round",
            active,
            "replay",
            replay,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        default=BASE / "runs" / "final10" / "Full" / "11",
    )
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    verify(args.run, args.replay)
