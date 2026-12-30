"""Audit the main logs, then export Tables 4–10 and Figure 1 data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCH = "ArchiveStaged8"
SIZES = (20, 50)
FIXED = "FrozenTeacher"
RECUR = "RecursiveFixedTemp"
METHODS = ["Greedy", FIXED, "RecursiveBase", RECUR, "Full"]
ARMS = set(METHODS[1:] + ["NoRollback", "NoCapacity", "TrainK4", "TrainK8",
                          "TrainK32", "Target40", "Target80"])


def check(condition, message):
    if not condition:
        raise ValueError(message)


def audit(trace):
    check(set(trace.arm) == ARMS, "Expected all 11 arms. Use --stage all.")
    for arm, group in trace.groupby("arm"):
        check(set(group.seed) == {11, 22, 33, 44, 55}, arm)
        for seed, run in group.groupby("seed"):
            check(run["round"].tolist() == list(range(1, 11)), (arm, seed))
            active, temp, score = 0, 1.0, None
            target = {"Target40": .4, "Target80": .8}.get(arm, .6)
            for t in run.itertuples():
                key = (arm, seed, t.round)
                check(t.parent == active and t.steps == 40, key)
                check(t.teacher == (0 if arm == FIXED else active), key)
                check(abs(t.temperature - temp) < 1e-9, key)
                if arm not in {FIXED, RECUR, "RecursiveBase"}:
                    temp = np.clip(temp * np.exp(.55 * (target - t.ratio)), .65, 1.75)
                check(abs(t.next_temperature - temp) < 1e-9, key)
                # The initial validation score is available only in a fresh training run.
                if score is not None:
                    accept = arm == "NoRollback" or t.candidate_hv_ratio > score + 1e-10
                    check(t.accepted == int(accept), key)
                if t.accepted:
                    active, score = t.round, t.candidate_hv_ratio
                elif score is None:
                    score = t.active_hv_ratio
                check(t.active == active and abs(score - t.active_hv_ratio) < 1e-9, key)


def export(src, labels, out):
    trace = pd.read_csv(src / "rounds.csv")
    audit(trace)
    raw = pd.read_csv(src / "per_instance.csv")
    keys = ["arm", "n", "decoder", "paths", "seed"]
    metrics = ["igd", "hv_ratio", "coverage_pct"]
    check(not raw.duplicated(keys + ["instance"]).any(), "Duplicate instance")
    check((raw.groupby(keys).size() == 200).all(), "Expected 200 instances per group")
    avg = raw.groupby(keys)[metrics].mean()
    saved = pd.read_csv(src / "per_seed.csv").set_index(keys).sort_index()
    pd.testing.assert_frame_equal(avg, saved[metrics], atol=1e-11, rtol=1e-10)
    stats = avg.groupby(level=[0, 1, 2]).mean()
    sd = avg.igd.groupby(level=[0, 1, 2]).std()
    out.mkdir(parents=True, exist_ok=True)

    def save(number, rows):
        pd.DataFrame(rows).to_csv(out / f"table{number}.csv", index=False, encoding="utf-8-sig")

    def perf(arm, decoders):
        row = {"arm": arm}
        for decoder in decoders:
            for n in SIZES:
                if arm == "Greedy" and decoder != "Det":
                    continue
                k = (arm, n, "Greedy" if arm == "Greedy" else decoder)
                value = f"{1000 * stats.igd[k]:.3f}"
                if arm != "Greedy":
                    value += f" ± {1000 * sd[k]:.3f}"
                row[f"{decoder}_{n}"] = value
        return row

    save(4, [perf(a, ["Det", ARCH]) for a in METHODS])
    save(5, [dict(arm=a, **{f"{m}_{n}": stats.loc[(a,n,ARCH), m]
                            for m in metrics[1:] for n in SIZES}) for a in METHODS[1:]])
    paired = []
    for d in ["Det", ARCH]:
        for n in SIZES:
            part = raw[(raw.decoder == d) & (raw.n == n) & raw.arm.isin([FIXED, RECUR])]
            vals = part.groupby(["instance", "arm"]).igd.mean().unstack()
            check(vals.shape == (200, 2) and not vals.isna().any().any(), "Pair mismatch")
            diff = vals[FIXED] - vals[RECUR]
            a, b = vals[FIXED].mean(), vals[RECUR].mean()
            paired.append(dict(decoder=d, n=n, fixed=round(a*1000,3), recursive=round(b*1000,3),
                               reduction_pct=round(100*(1-b/a),2), lower=sum(diff>1e-12),
                               equal=sum(diff.abs()<=1e-12), higher=sum(diff< -1e-12)))
    save(6, paired)
    save(7, [perf(a, ["Det", ARCH]) for a in [RECUR, "NoCapacity", "NoRollback", "Full"]])
    h = pd.read_csv(labels).query("decoder == 'ParetoArchive' and proposal_groups == 1").copy()
    check(len(h) == 6 and (h.seeds == 3).all(), "Expected single-preference rule experiment")
    h["IGD"] = [f"{1000*x:.3f} ± {1000*y:.3f}" for x,y in zip(h.igd, h.igd_seed_sd)]
    save(8, h.pivot(index="label_rule", columns="n", values="IGD").loc[
        ["WeightedSum","WeightedTchebycheff","Hybrid"]].reset_index())
    last = trace[trace["round"] == 10].groupby("arm").mean(numeric_only=True)
    seconds = trace.groupby(["arm","seed"]).seconds.sum().groupby(level=0).mean()
    save(9, [dict(M=m, gap_pct=last.label_gap_pct[a], **perf(a,[ARCH]), train_s=seconds[a])
             for m,a in [(4,"TrainK4"),(8,"TrainK8"),(16,"Full"),(32,"TrainK32")]])
    save(10, [dict(target=v, actual_pct=100*last.ratio[a], gap_pct=last.label_gap_pct[a],
                   **perf(a,[ARCH])) for v,a in [(.4,"Target40"),(.6,"Full"),(.8,"Target80")]])
    fig = trace[trace.arm.isin([FIXED, RECUR])].groupby(["arm","round"])[
        ["label_gap_pct", "label_optimal_pct"]].agg(["mean","std"])
    fig.columns = ["_".join(c) for c in fig.columns]
    fig.to_csv(out / "figure1.csv")
    print(f"Checked {len(trace)} rounds, {len(raw)} instance records.")
    print(pd.DataFrame(paired).to_string(index=False))
    print("Table 8 source:", labels)
    print("Output:", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, default=ROOT/"results/main")
    p.add_argument("--labels", type=Path, default=ROOT/"results/labels.csv")
    p.add_argument("--out", type=Path, default=ROOT/"build")
    args = p.parse_args()
    export(args.main, args.labels, args.out)
