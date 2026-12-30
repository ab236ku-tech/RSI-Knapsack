"""Experiment utilities. The exact solver is used only by EvaluationSet."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from policy import Policy
from problem import exact_front, instances, metrics, objectives


def setup(device, threads):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Try --device cpu")
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    return device


def read_json(file):
    return json.loads(Path(file).read_text(encoding="utf-8"))


def save_json(file, d):
    Path(file).write_text(
        json.dumps(d, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_csv(file, rows):
    if not rows:
        raise ValueError("Expected nonempty results")
    with open(file, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def make_model(cfg, device, source=None):
    model = Policy(**cfg["model"]).to(device)
    if source is not None:
        model.load_state_dict(
            torch.load(source, map_location=device, weights_only=True)
        )
    return model.eval()


def tensor_batch(x, c, p, device):
    return (
        torch.as_tensor(x, dtype=torch.long, device=device),
        torch.as_tensor(c, dtype=torch.long, device=device),
        torch.as_tensor(p, dtype=torch.float32, device=device),
    )


def chunks(length, batch):
    for start in range(0, length, batch):
        yield slice(start, min(start + batch, length))


class EvaluationSet:
    def __init__(self, cfg, split, n):
        if split not in ("val", "test"):
            raise ValueError(split)
        code = 100 if split == "val" else 200
        self.items, self.capacity = instances(
            n,
            cfg[split + "_size"],
            cfg["eval_seed" if split == "val" else "test_seed"],
            code,
            n,
        )
        self.pref = np.linspace(0, 1, cfg["preference_count"], dtype=np.float32)
        self.batch = cfg["batch"] * 2
        self.fronts = [
            exact_front(x, c) for x, c in zip(self.items, self.capacity, strict=True)
        ]

    def save(self, file):
        np.savez_compressed(
            file,
            items=self.items,
            capacity=self.capacity,
            pref=self.pref,
            exact=np.vstack(self.fronts),
            lengths=list(map(len, self.fronts)),
        )

    def summarize(self, values):
        details = [
            metrics(v, truth, self.pref)
            for v, truth in zip(values, self.fronts, strict=True)
        ]
        if len(details) != len(self.items):
            raise ValueError("Incomplete predictions")
        means = {k: float(np.mean([r[k] for r in details])) for k in details[0]}
        return means, details, np.asarray(values)

    @torch.no_grad()
    def evaluate(self, model):
        model.eval()
        device = next(model.parameters()).device
        m = len(self.pref)
        rows = np.arange(len(self.items) * m)
        values = []
        for sl in chunks(len(rows), self.batch):
            ix = rows[sl] // m
            x, c, p = self.items[ix], self.capacity[ix], self.pref[rows[sl] % m]
            seq = model.decode(*tensor_batch(x, c, p, device)).cpu().numpy()
            values.append(objectives(x, c, seq)[:, 0])
        return self.summarize(np.vstack(values).reshape(-1, m, 2))


def fresh_folder(path):
    path = Path(path)
    for i in range(10000):
        out = path if not i else path.with_name(f"{path.name}_{i:02d}")
        try:
            out.mkdir(parents=True, exist_ok=False)
            return out
        except FileExistsError:
            pass
    raise FileExistsError(path)
