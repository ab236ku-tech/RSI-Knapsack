"""Run matched RSI ablations. One process per output directory."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse, csv, hashlib, platform, shutil, time, zipfile
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from train import BASE, check, improve
from verify import verify
from quality import label_quality
from experiment import EvaluationSet, make_model, read_json, save_json, setup, write_csv
from problem import greedy, metrics, nondominated
from decoder import propose, archive_indices

CORE = {
    "Full": {},
    "FrozenTeacher": dict(frozen=True, adaptive=False),
    "RecursiveFixedTemp": dict(adaptive=False),
    "RecursiveBase": dict(adaptive=False, capacity=False),
    "NoCapacity": dict(capacity=False),
    "NoRollback": dict(rollback=False),
}
EXTRA = {
    "TrainK4": dict(samples=4),
    "TrainK8": dict(samples=8),
    "TrainK32": dict(samples=32),
    "Target40": dict(target=0.4),
    "Target80": dict(target=0.8),
}
PROTOCOL = read_json(BASE / "protocol.json")
MAIN = ["Greedy", "FrozenTeacher", "RecursiveBase", "RecursiveFixedTemp", "Full"]
STAGED = "ArchiveStaged8"
SEEDS = PROTOCOL["seeds"]


def config(arm, seed, smoke):
    c = read_json(BASE / "config.json")
    c.update(
        seed=seed,
        arm=arm,
        head_lr=0.02,
        adaptive=True,
        capacity=True,
        rollback=True,
        frozen=False,
        target=0.6,
    )
    c.update((CORE | EXTRA)[arm])
    c["model"]["capacity_head"] = c["capacity"]
    if smoke:
        c.update(
            train_size=12,
            batch=6,
            epochs=1,
            val_size=3,
            test_size=3,
            rounds=2,
            preference_count=5,
            model=dict(c["model"], dim=16, layers=1),
        )
    check(c)
    return c


def rows(file):
    with open(file, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run_train(d, c, device, val, runtime):
    save_json(d / "config.json", c)
    save_json(d / "runtime.json", runtime)
    torch.manual_seed(c["seed"])
    net = make_model(c, device)
    torch.save(net.state_dict(), d / "M0.pt")
    score, _, pts = val.evaluate(net)
    np.save(d / "M0_val.npy", pts)
    improve(
        c,
        c["seed"],
        net,
        val,
        score,
        d,
        fixed_teacher=deepcopy(net) if c["frozen"] else None,
        adaptive=c["adaptive"],
    )


def import_full(d, c, old, runtime):
    # Copy only the first ten rounds of a complete local convergence run.
    src = old / ("seed" + str(c["seed"]))
    cfg = read_json(src / "config.json")
    for key, val in cfg.items():
        if key in c and key not in ("rounds", "test_seed") and c[key] != val:
            raise ValueError(f"Cannot reuse {key} from {src}")
    if (
        cfg.get("mode") != "RSI-Transformer-AdaptiveTemp-CapacityAware"
        or cfg["rounds"] < 10
    ):
        raise ValueError("Expected the original capacity-aware convergence experiment")
    rt = read_json(src / "runtime.json")
    if any(rt[k] != runtime[k] for k in ("device", "torch", "numpy")):
        raise ValueError("Environment differs. Run without --reuse.")
    save_json(d / "config.json", c)
    save_json(d / "runtime.json", rt)
    for f in ("M0.pt", "M0_val.npy"):
        shutil.copy2(src / f, d / f)
    for i in range(1, 11):
        f = f"r{i:02d}"
        shutil.copytree(src / f, d / f)
    rr = rows(src / "rounds.csv")[:10]
    write_csv(d / "rounds.csv", rr)
    active = int(rr[-1]["active"])
    shutil.copy2(
        d / f"r{active:02d}" / "candidate.pt" if active else d / "M0.pt", d / "final.pt"
    )
    verify(d, True)


def train_one(root, c, device, val, runtime, old, replay):
    d = root / c["arm"] / str(c["seed"])
    if (d / "trained.json").exists():
        if read_json(d / "config.json") != c:
            raise ValueError("Config conflict")
        if replay:
            verify(d, True)
        return
    if d.exists():
        d.rename(d.with_name(d.name + ".partial" + str(time.time_ns())))
    d.mkdir(parents=True)
    reuse = bool(old and c["arm"] == "Full")
    if reuse:
        import_full(d, c, old, runtime)
    else:
        run_train(d, c, device, val, runtime)
    verify(d, replay and not reuse)
    records = []
    for i in range(1, c["rounds"] + 1):
        rd = d / f"r{i:02d}"
        a = read_json(rd / "decision.json")
        with np.load(rd / "samples.npz") as data:
            a.update(label_quality(data))
        fields = (
            "round",
            "parent",
            "teacher",
            "active",
            "accepted",
            "temperature",
            "next_temperature",
            "ratio",
            "candidate_hv_ratio",
            "active_hv_ratio",
            "candidate_igd",
            "active_igd",
            "loss",
            "steps",
            "label_gap_pct",
            "label_optimal_pct",
            "seconds",
        )
        records.append(dict(arm=c["arm"], seed=c["seed"], **{k: a[k] for k in fields}))
    write_csv(d / "trace.csv", records)
    save_json(d / "trained.json", dict(reused=reuse, verified=True))


def measure(ds, points):
    details = []
    for a, truth in zip(points, ds.fronts, strict=True):
        front = nondominated(a)
        w = np.column_stack((ds.pref, 1 - ds.pref))
        # Weighted gap of the returned set, comparable even for variable front lengths.
        best = front[(front @ w.T).argmax(0)]
        v = metrics(best, truth, ds.pref)
        from problem import hv

        scale = truth.max(0).clip(min=1)
        dist = np.linalg.norm((truth[:, None, :] - front[None, :, :]) / scale, axis=-1)
        details.append(
            dict(
                igd=dist.min(1).mean(),
                hv_ratio=hv(front) / hv(truth),
                coverage_pct=100 * (dist.min(1) == 0).mean(),
                set_gap_pct=v["gap_pct"],
                nd_count=len(front),
            )
        )
    return details


def evaluate(d, arm, seed, sets, device):
    if (d / "evaluated.json").exists():
        return
    net = (
        None
        if arm == "Greedy"
        else make_model(read_json(d / "config.json"), device, d / "final.pt")
    )
    stats = []
    detail = []
    for n, ds in sets.items():

        def sync():
            if device == "cuda":
                torch.cuda.synchronize()

        def start():
            sync()
            return time.perf_counter()

        def emit(name, points, k, t):
            elapsed = start() - t
            r = measure(ds, points)
            key = dict(arm=arm, seed=seed, n=n, decoder=name, paths=len(ds.pref) * k)
            stats.append(
                dict(
                    **key,
                    infer_ms=1000 * elapsed / len(r),
                    **{j: np.mean([a[j] for a in r]) for j in r[0]},
                )
            )
            detail.extend(dict(**key, instance=i, **a) for i, a in enumerate(r))
            np.savez_compressed(
                d / f"points_{n}_{name}.npz",
                points=np.vstack(points),
                lengths=list(map(len, points)),
            )

        if net is None:
            t = start()
            emit(
                "Greedy",
                [greedy(x, c, ds.pref) for x, c in zip(ds.items, ds.capacity)],
                1,
                t,
            )
            continue
        scheme = tuple(PROTOCOL["schedule"][str(n)])

        def draw(k, temp):
            return propose(
                net, ds.items, ds.capacity, ds.pref, k, temp, 720001 + n + seed
            )[1]

        def archive(v):
            return [x.reshape(-1, 2)[archive_indices(x, len(ds.pref))] for x in v]

        t = start()
        det = draw(1, 1.0)[:, :, 0]
        emit("Det", det, 1, t)
        t = start()
        v = draw(8, scheme)
        np.testing.assert_array_equal(v[:, :, 0], det)
        emit(STAGED, archive(v), 8, t)
        if arm == "Full":
            t = start()
            v = draw(8, {20: 1.4, 50: 1.0}[n])
            drawtime = start() - t
            w = np.column_stack([ds.pref, 1 - ds.pref])
            t = start()
            ix = (v * w[None, :, None, :]).sum(-1).argmax(-1)
            emit(
                "Best8",
                v[np.arange(len(v))[:, None], np.arange(len(w)), ix],
                8,
                t - drawtime,
            )
            t = start()
            emit("ArchiveFixed8", archive(v), 8, t - drawtime)
            for k in (1, 2, 4, 16, 32):
                t = start()
                emit(f"ArchiveStaged{k}", archive(draw(k, scheme)), k, t)
    write_csv(d / "metrics.csv", stats)
    write_csv(d / "instances.csv", detail)
    save_json(d / "evaluated.json", dict(complete=True))


def aggregate(data, keys, metrics):
    groups = {}
    for x in data:
        groups.setdefault(tuple(x[k] for k in keys), []).append(x)
    out = []
    for ids, g in groups.items():
        row = dict(zip(keys, ids))
        row["runs"] = len(g)
        for k in metrics:
            x = np.array([float(t[k]) for t in g])
            if not np.isfinite(x).all():
                raise ValueError(k)
            row[k] = x.mean()
            row[k + "_sd"] = x.std(ddof=1) if len(x) > 1 else ""
        out.append(row)
    return out


def summarize(root, arms, seeds, smoke):
    dirs = [root / a / str(s) for a in arms for s in seeds]
    data = [r for d in [root / "Greedy"] + dirs for r in rows(d / "metrics.csv")]
    trace = [r for d in dirs for r in rows(d / "trace.csv")]
    cols = ["igd", "hv_ratio", "coverage_pct", "set_gap_pct", "nd_count", "infer_ms"]
    report = root / ("all" if len(arms) > len(CORE) else "core")
    report.mkdir(exist_ok=True)

    def put(name, x):
        write_csv(report / (name + ".csv"), x)

    put("per_seed", data)
    put("rounds", trace)
    put(
        "round_means",
        aggregate(
            trace,
            ["arm", "round"],
            [
                "accepted",
                "temperature",
                "ratio",
                "active_igd",
                "active_hv_ratio",
                "loss",
                "label_gap_pct",
            ],
        ),
    )
    summary = aggregate(data, ["arm", "n", "decoder", "paths"], cols)
    put("summary", summary)
    main = [
        x
        for x in summary
        if x["arm"] in MAIN and x["decoder"] in ("Greedy", "Det", STAGED)
    ]
    put("comparison", main)
    put(
        "ablation",
        [x for x in summary if x["arm"] in CORE and x["decoder"] in ("Det", STAGED)],
    )
    put("decoding", [x for x in summary if x["arm"] == "Full"])
    if len(arms) > len(CORE):
        put("sensitivity", [x for x in summary if x["arm"] in ["Full", *EXTRA]])
    lookup = {(x["arm"], x["seed"], x["n"], x["decoder"]): x for x in data}
    paired = []
    for effect, a, b in [
        ("teacher", "RecursiveFixedTemp", "FrozenTeacher"),
        ("temperature", "Full", "RecursiveFixedTemp"),
        ("capacity", "Full", "NoCapacity"),
        ("rollback", "Full", "NoRollback"),
    ]:
        for seed in seeds:
            for n in ("20", "50"):
                for dec in ("Det", STAGED):
                    x, y = [lookup[m, str(seed), n, dec] for m in (a, b)]
                    paired.append(
                        dict(
                            effect=effect,
                            with_arm=a,
                            without_arm=b,
                            seed=seed,
                            n=n,
                            decoder=dec,
                            igd_gain=float(y["igd"]) - float(x["igd"]),
                            hv_gain=float(x["hv_ratio"]) - float(y["hv_ratio"]),
                        )
                    )
    put("paired", paired)
    put(
        "paired_means",
        aggregate(paired, ["effect", "n", "decoder"], ["igd_gain", "hv_gain"]),
    )
    costs = []
    for d in dirs:
        rr = rows(d / "trace.csv")
        seq = np.array([float(r["active_igd"]) for r in rr])
        drops = seq[1:] - seq[:-1]
        costs.append(
            dict(
                arm=rr[0]["arm"],
                seed=rr[0]["seed"],
                train_seconds=sum(float(r["seconds"]) for r in rr),
                steps=sum(int(r["steps"]) for r in rr),
                accept_rate=np.mean([int(r["accepted"]) for r in rr]),
                mean_label_gap_pct=np.mean([float(r["label_gap_pct"]) for r in rr]),
                last_label_gap_pct=rr[-1]["label_gap_pct"],
                igd_increases=int((drops > 1e-10).sum()),
                max_igd_increase=max(0.0, drops.max()),
            )
        )
    put("cost_seed", costs)
    put("cost", aggregate(costs, ["arm"], list(costs[0])[2:]))
    put(
        "per_instance",
        [r for d in [root / "Greedy"] + dirs for r in rows(d / "instances.csv")],
    )
    package = root / ("SMOKE_ONLY.zip" if smoke else "results_" + report.name + ".zip")
    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
        for p in [
            *report.glob("*.csv"),
            root / "manifest.json",
            *[
                d / f
                for d in dirs
                for f in ("config.json", "runtime.json", "trained.json")
            ],
        ]:
            z.write(p, p.relative_to(root))
    print("RESULT", package.resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    ap.add_argument("--stage", choices=["core", "all"], default="all")
    ap.add_argument("--out", type=Path, default=BASE / "runs" / "final10")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reuse", type=Path)
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    if args.smoke and args.reuse:
        ap.error("Smoke cannot use old weights")
    root = args.out / "smoke" if args.smoke else args.out
    root.mkdir(parents=True, exist_ok=True)
    device = setup(args.device, 2)
    runtime = dict(
        device=device,
        threads=2,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        gpu=torch.cuda.get_device_name() if device == "cuda" else None,
    )
    manifest = dict(
        runtime=runtime,
        smoke=args.smoke,
        code={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [*BASE.glob("*.py"), *BASE.glob("*.json")]
        },
    )
    file = root / "manifest.json"
    if file.exists() and manifest != read_json(file):
        raise ValueError("Environment/code changed, use a fresh --out")
    save_json(file, manifest)
    seeds = SEEDS[:1] if args.smoke else SEEDS
    arms = list(CORE) if args.stage == "core" else list(CORE | EXTRA)
    c = config("Full", seeds[0], args.smoke)
    val = EvaluationSet(c, "val", c["selection_n"])
    val.save(root / "validation.npz")
    for a in arms:
        for s in seeds:
            print("Training/checking", a, s, flush=True)
            train_one(
                root,
                config(a, s, args.smoke),
                device,
                val,
                runtime,
                args.reuse,
                args.replay,
            )
    sets = {n: EvaluationSet(c, "test", n) for n in c["test_n"]}
    for n, ds in sets.items():
        ds.save(root / f"test_{n}.npz")
    (root / "Greedy").mkdir(exist_ok=True)
    evaluate(root / "Greedy", "Greedy", 0, sets, device)
    for a in arms:
        for s in seeds:
            print("Testing", a, s, flush=True)
            evaluate(root / a / str(s), a, s, sets, device)
    summarize(root, arms, seeds, args.smoke)


if __name__ == "__main__":
    main()
