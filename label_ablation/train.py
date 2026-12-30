"""Train a single policy. No test instances are created here."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import platform
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from adaptive import observe
from experiment import (
    EvaluationSet,
    chunks,
    fresh_folder,
    make_model,
    read_json,
    save_json,
    setup,
    tensor_batch,
    write_csv,
)
from labels import MODEL, RULES, TCHE, choose, proposal_preferences, run_name
from problem import instances, objectives, rng_for


def check(cfg):
    for k in (
        "n",
        "train_size",
        "val_size",
        "test_size",
        "samples",
        "rounds",
        "epochs",
        "batch",
    ):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(k)
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("Invalid training seed")
    if cfg["samples"] < 2 or cfg["preference_count"] < 2:
        raise ValueError("Need at least two samples and two evaluation preferences")
    if cfg["learning_rate"] <= 0 or cfg["temperature"] <= 0:
        raise ValueError("Learning rate and temperature must be positive")
    if (
        cfg["label_rule"] not in RULES
        or cfg["groups"] not in (1, 4)
        or cfg["samples"] % cfg["groups"]
        or not 0 < cfg["hybrid_alpha"] < 1
    ):
        raise ValueError("Invalid pseudo-label settings")
    if cfg["model"]["dim"] % cfg["model"]["heads"]:
        raise ValueError("dim must be divisible by heads")


def generate(teacher, cfg, seed, r, dest):
    """One fresh preference per instance. Teacher weights are frozen throughout this round."""
    teacher.eval()
    dev = next(teacher.parameters()).device
    size, n, k = cfg["train_size"], cfg["n"], cfg["samples"]
    x, c = instances(n, size, seed, 1, r)
    p = rng_for(seed, 2, r).random(size, dtype=np.float32)
    gen = torch.Generator(device=dev).manual_seed(
        int(rng_for(seed, 3, r).integers(2**62))
    )
    groups = cfg["groups"]
    proposals = proposal_preferences(p, groups)
    seq = []
    for sl in chunks(size, cfg["batch"]):
        args = tensor_batch(
            np.repeat(x[sl], groups, axis=0),
            np.repeat(c[sl], groups),
            proposals[sl].reshape(-1),
            dev,
        )
        actions = teacher.decode(
            *args, k=k // groups, generator=gen, temperature=cfg["temperature"]
        )
        seq.append(actions.cpu().numpy().reshape(-1, k, n))
    seq = np.concatenate(seq)
    vals = objectives(x, c, seq)
    scores, win, extras, diagnostics = choose(
        vals, p, cfg["label_rule"], cfg["hybrid_alpha"]
    )
    target = seq[np.arange(size), win]
    np.savez_compressed(
        dest,
        proposal_pref=proposals,
        **extras,
        items=x,
        capacity=c,
        pref=p,
        actions=seq.astype(np.int32),
        values=vals,
        scores=scores,
        winner=win,
        target=target.astype(np.int32),
    )
    stats = dict(
        **diagnostics,
        mean_sample_score=scores.mean().item(),
        mean_winner_score=scores[np.arange(size), win].mean().item(),
        candidate_count=size * k,
        label_count=size,
        sampled_choices=int((seq >= 0).sum()),
        target_tokens=int((target >= 0).sum()),
    )
    return (x, c, p, target), stats


def update(model, opt, data, cfg, seed, r):
    """Train on selected trajectories only; no validation targets enter this step."""
    model.train()
    dev = next(model.parameters()).device
    x, c, p, y = data
    args = tensor_batch(x, c, p, dev) + (torch.as_tensor(y, device=dev),)
    losses = []
    for epoch in range(cfg["epochs"]):
        order = rng_for(seed, 4, r, epoch).permutation(len(x))
        loss_sum, steps = 0.0, 0
        for sl in chunks(len(x), cfg["batch"]):
            idx = torch.as_tensor(order[sl], device=dev)
            batch = [a[idx] for a in args]
            opt.zero_grad(set_to_none=True)
            loss = model.loss(*batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            loss_sum += loss.item() * len(idx)
            steps += 1
        losses.append(
            dict(epoch=epoch + 1, mean_batch_loss=loss_sum / len(x), steps=steps)
        )
    return losses


def improve(cfg, seed, current, val, base_scores, out):
    name = MODEL
    rule = cfg["label_rule"]
    temperature = cfg["temperature"]
    # Three scalar logit coefficients share no fan-in with the backbone.
    backbone = [p for p in current.parameters() if p is not current.fit]
    opt = torch.optim.Adam(
        [
            dict(params=backbone, lr=cfg["learning_rate"]),
            dict(params=[current.fit], lr=cfg["head_lr"]),
        ]
    )
    all_rows = []
    active = 0
    best = base_scores
    for r in range(1, cfg["rounds"] + 1):
        tick = time.perf_counter()
        sub = out / f"r{r:02d}"
        sub.mkdir()
        parent = active
        teacher_id = parent
        teacher = current
        data, stats = generate(
            teacher, dict(cfg, temperature=temperature), seed, r, sub / "samples.npz"
        )
        with np.load(sub / "samples.npz") as datafile:
            feedback = observe(datafile["actions"], temperature)
        stats.update(feedback)
        temperature = feedback["next_temperature"]
        # Roll back both Adam moments and policy on rejection.
        saved = deepcopy(current.state_dict()), deepcopy(opt.state_dict())
        history = update(current, opt, data, cfg, seed, r)
        write_csv(sub / "loss.csv", history)
        candidate, _, values = val.evaluate(current)
        np.save(sub / "val_points.npy", values)
        torch.save(current.state_dict(), sub / "candidate.pt")
        accepted = candidate["hv_ratio"] > best["hv_ratio"] + 1e-10
        if accepted:
            active, best = r, candidate
        else:
            current.load_state_dict(saved[0])
            opt.load_state_dict(saved[1])
        row = dict(
            model=name,
            label_rule=rule,
            proposal_groups=cfg["groups"],
            train_items=cfg["n"],
            seed=seed,
            round=r,
            parent=parent,
            teacher=teacher_id,
            accepted=int(accepted),
            active=active,
            **stats,
            steps=sum(h["steps"] for h in history),
            loss=history[-1]["mean_batch_loss"],
            **{"candidate_" + k: v for k, v in candidate.items()},
            **{"active_" + k: v for k, v in best.items()},
            seconds=round(time.perf_counter() - tick, 3),
        )
        if current.fit is not None:
            for key, v in zip(
                ("exact_fit", "terminal_slack", "terminal_bias"),
                current.fit.detach().cpu().tolist(),
                strict=True,
            ):
                row[key] = v
        save_json(sub / "decision.json", row)
        all_rows.append(row)
        write_csv(out / "rounds.csv", all_rows)
        print(
            f"{seed:>4} {name} {rule} r{r:02d} teacher=M{teacher_id} "
            f"candidate HV ratio={candidate['hv_ratio']:.5f} -> M{active} "
            f"HV={best['hv_ratio']:.5f} IGD={best['igd']:.5f} ({row['seconds']}s)",
            flush=True,
        )
    torch.save(current.state_dict(), out / "final.pt")
    return all_rows


BASE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(
        description="Train one recursively updated knapsack policy."
    )
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--rule", choices=RULES, default=TCHE)
    parser.add_argument("--groups", type=int, choices=[1, 4], default=1)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    cfg = read_json(BASE / "config.json")
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg.update(label_rule=args.rule, groups=args.groups, scalar=args.rule)
    check(cfg)
    device = setup(args.device, 2)
    out = fresh_folder(args.out or BASE / "runs" / run_name(args.rule, cfg["seed"]))
    print("Run directory", out.resolve(), flush=True)
    save_json(out / "config.json", cfg)
    save_json(
        out / "runtime.json",
        dict(
            python=platform.python_version(),
            numpy=str(np.__version__),
            torch=str(torch.__version__),
            device=device,
            threads=2,
        ),
    )
    val = EvaluationSet(cfg, "val", cfg["selection_n"])
    val.save(out / "validation.npz")
    torch.manual_seed(cfg["seed"])
    model = make_model(cfg, device)
    torch.save(model.state_dict(), out / "M0.pt")
    base, _, points = val.evaluate(model)
    np.save(out / "M0_val.npy", points)
    rows = improve(
        cfg,
        cfg["seed"],
        model,
        val,
        base,
        out,
    )
    save_json(
        out / "model_info.json",
        dict(
            model=MODEL,
            label_rule=args.rule,
            proposal_groups=args.groups,
            seed=cfg["seed"],
            train_n=cfg["n"],
            attempts=len(rows),
            accepted=sum(row["accepted"] for row in rows),
            final_round=rows[-1]["active"],
            initial_validation=base,
            final_validation={k: rows[-1]["active_" + k] for k in base},
            candidates=sum(row["candidate_count"] for row in rows),
        ),
    )
    print("Final weights", out.resolve() / "final.pt")


if __name__ == "__main__":
    main()
