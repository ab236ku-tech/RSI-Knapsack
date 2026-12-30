"""Run a controlled comparison of pseudo-label selection for recursive self-training."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

from evaluate import evaluate
from experiment import read_json, save_json, setup
from labels import RULES, run_name
from train import BASE
from verify import verify


def reserve(out):
    for i in range(10000):
        root = out if i == 0 else out.with_name(f"{out.name}_{i:02d}")
        if root.with_name(root.name + "_results.zip").exists():
            continue
        try:
            root.mkdir(parents=True)
        except FileExistsError:
            continue
        return root
    raise FileExistsError(out)


def train_one(root, rule, seed, device, groups):
    dest = root / run_name(rule, seed)
    subprocess.run(
        [
            sys.executable,
            str(BASE / "train.py"),
            "--device",
            device,
            "--seed",
            str(seed),
            "--rule",
            rule,
            "--groups",
            str(groups),
            "--out",
            str(dest),
        ],
        check=True,
    )
    verify(dest)


def check_pairing(root, seed, rules):
    # Only re-trained arms have raw first-round samples.
    def load(rule):
        branch = root / run_name(rule, seed)
        with np.load(branch / "r01" / "samples.npz") as z:
            return {
                key: z[key]
                for key in (
                    "items",
                    "capacity",
                    "pref",
                    "proposal_pref",
                    "actions",
                    "values",
                )
            }

    base = load(rules[0])
    for rule in rules[1:]:
        other = load(rule)
        for key in base:
            np.testing.assert_array_equal(base[key], other[key])
        torch.testing.assert_close(
            *[
                torch.load(
                    root / run_name(m, seed) / "M0.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                for m in (rules[0], rule)
            ],
            rtol=0,
            atol=0,
        )


def export(root):
    target = root.with_name(root.name + "_results.zip")
    files = [root / "protocol.json"]
    for seed in read_json(root / "protocol.json")["seeds"]:
        for rule in RULES:
            path = root / run_name(rule, seed)
            files.extend(
                path / x
                for x in (
                    "config.json",
                    "rounds.csv",
                    "runtime.json",
                    "model_info.json",
                    "final.pt",
                )
            )
    files.extend(sorted((root / "results").glob("*")))
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in files:
            if p.is_file():
                z.write(p, p.relative_to(root))
    print("Results:", target.resolve(), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument(
        "--groups",
        type=int,
        choices=[1, 4],
        default=1,
        help="1x16 or 4x4 proposals per training instance",
    )
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    device = setup(args.device, 2)
    recreate = True
    protocol = read_json(BASE / "protocol.json")
    protocol.update(
        groups=args.groups,
        device=device,
        retrained_linear=recreate,
        hybrid_alpha=read_json(BASE / "config.json")["hybrid_alpha"],
    )
    root = reserve(
        args.out
        or BASE / "runs" / ("experiment" if args.groups == 1 else "multi_preference")
    )
    save_json(root / "protocol.json", protocol)
    print("Saving to", root.resolve(), flush=True)
    rules = RULES
    for seed in protocol["seeds"]:
        for rule in rules:
            train_one(root, rule, seed, device, args.groups)
        check_pairing(root, seed, rules)
    evaluate(root, device)
    export(root)


if __name__ == "__main__":
    main()
