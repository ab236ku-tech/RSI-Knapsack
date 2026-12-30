"""Replot the two panels of Figure 1 without requiring CJK fonts."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parents[1]/"build")
folder = parser.parse_args().dir
data = pd.read_csv(folder/"figure1.csv")
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
for ax, metric, title in zip(axes, ["label_gap_pct", "label_optimal_pct"],
                              ["(a) Relative gap (%)", "(b) Optimal labels (%)"]):
    for arm, name, style, color in [
        ("RecursiveFixedTemp", "Recursive teacher", "o-", "#12659A"),
        ("FrozenTeacher", "Fixed teacher", "s--", "#BD551D")
    ]:
        rows = data[data.arm == arm]
        x = rows["round"].to_numpy()
        mean = rows[metric+"_mean"].to_numpy()
        sd = rows[metric+"_std"].to_numpy()
        ax.plot(x, mean, style, color=color, label=name, markersize=4)
        ax.fill_between(x, mean-sd, mean+sd, color=color, alpha=.13)
    ax.set(xlabel="Round", title=title, xticks=range(1,11))
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_yscale("log")
axes[1].legend(loc="center right", frameon=False)
fig.savefig(folder/"figure1.png", dpi=240)
