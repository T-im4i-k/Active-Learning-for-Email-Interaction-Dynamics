"""Reproduce the manuscript's tables and figure with python paper/analyze_results.py.

Run in the project environment with the four test versions installed locally.
The CSVs in paper/build contain aggregate measurements, never recipient records.
"""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from email_outreach.sae_based_mab.config import ContextualBanditMetrics
from email_outreach.sae_based_mab.metrics import calculate_auc
from email_outreach.utils.constants import ROOT_FOLDER

PAPER = Path(__file__).resolve().parent
TEST = ROOT_FOLDER / "experiments/test_set/1/contextual_bandit"
VERSIONS = ("true_baseline", "full_model", "feedback_only", "scoring_only")
BUDGETS = (5, 15, 25, 35, 50, 75)
TARGETS = (80, 90, 95)
GRID = np.arange(1001)  # tenths of a percentage point


def campaign_results(campaign):
    """Match audience and outcome vectors across all versions of one campaign."""
    reference = None
    rows, curves = [], []
    for version in VERSIONS:
        root = TEST / version
        config = json.loads((root / "config.json").read_text())
        distinct = {}
        for rep in range(10):
            folder = root / f"exp_{campaign}_{rep}"
            fitted = json.loads((folder / "config.json").read_text())
            if not all(fitted[key] == value for key, value in config.items()):
                raise ValueError(f"Unexpected test configuration in {folder}")
            with gzip.open(folder / "results.csv.gz") as stream:
                digest = sha256(stream.read()).digest()
            if digest not in distinct:
                records = ContextualBanditMetrics.from_csv_gz(folder)
                labels = bytes(2 * m.present_in_prediction + m.opened for m in records)
                if reference is None:
                    reference = labels
                if reference != labels or any(m.mailshot_id != 0 for m in records):
                    raise ValueError(f"Campaign mismatch in {folder}")
                audience = [m for m in records if m.present_in_prediction]
                n = len(audience)
                k = int(0.15 * len(records) / 24)
                sizes = np.bincount([m.stage for m in audience])
                if sizes.tolist() != [k] * 24 + [n - 24 * k]:
                    raise ValueError(f"Unexpected batch sizes in {folder}")
                scores = np.array([m.prediction - m.stage for m in audience])
                opened = np.array([m.opened for m in audience])
                hits = np.flatnonzero(opened[np.argsort(scores)[::-1]]) + 1
                p = len(hits)
                # Integer ceilings avoid rounding errors at exact cutoffs.
                counts = np.searchsorted(hits, (GRID * n + 999) // 1000, side="right")
                curve = counts / p
                metrics = dict(
                    N=n,
                    P=p,
                    phase=24 * k / n,
                    AUC=calculate_auc(records),
                    first=np.searchsorted(hits, k, side="right") / p,
                    adaptive=np.searchsorted(hits, 24 * k, side="right") / p,
                    openers5=counts[50],
                )
                for budget in BUDGETS:
                    metrics[f"R{budget}"] = curve[10 * budget]
                for target in TARGETS:
                    sends = hits[(target * p + 99) // 100 - 1]
                    metrics[f"K{target}"] = sends
                    metrics[f"fraction{target}"] = sends / n
                distinct[digest] = rep, metrics, curve
            first_rep, metrics, curve = distinct[digest]
            rows.append(
                dict(
                    version=version,
                    campaign=campaign,
                    rep=rep,
                    first_rep=first_rep,
                    **metrics,
                )
            )
        curves.append(np.mean([item[2] for item in distinct.values()], axis=0))
    return rows, np.array(curves)


def report(runs):
    build = PAPER / "build"
    build.mkdir(exist_ok=True)
    runs.to_csv(build / "runs.csv", index=False)
    keys = ["version", "campaign"]
    unique = runs[runs.rep == runs.first_rep].drop(columns=["rep", "first_rep"])
    grouped = unique.groupby(keys)
    means = grouped.mean()
    means.assign(outputs=grouped.size()).to_csv(build / "campaigns.csv")
    print("Distinct runs", grouped.size().unstack())
    print("Campaign means", means.groupby(level=0).mean().T.round(6))
    print("Mean within-campaign SD", grouped.AUC.std().groupby(level=0).mean())
    print("All archived runs", runs.groupby(keys).mean().groupby(level=0).mean().T)
    baseline, full, feedback, scoring = (means.loc[v] for v in VERSIONS)
    for name, other in zip(
        ("SAE–TS", "feedback", "scoring"), (baseline, feedback, scoring)
    ):
        diff = full - other
        print("Full minus", name, diff.agg(["mean", "std", "min", "max"]).T)
        print("Positive differences", (diff > 0).sum())
    print("Paired AUC changes", full.AUC - baseline.AUC)
    print(
        "Campaigns at 90% recall after 24 batches",
        (means.adaptive >= 0.9).groupby(level=0).sum(),
    )
    # Sample whole paired campaigns, leaving their repetition means intact.
    delta = (full - baseline)[["AUC", "R5", "R15", "K90"]]
    rng = np.random.default_rng(42)
    boot = rng.choice(delta.to_numpy(), size=(100_000, len(delta)), axis=0)
    print(
        "Percentile intervals",
        delta.columns.tolist(),
        np.quantile(boot.mean(axis=1), [0.025, 0.975], axis=0),
    )


def plot(curves, phase):
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.65,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.55), layout="constrained")
    x = GRID / 10
    base, full, feedback, scoring = curves * 100
    for ax in (left, right):
        ax.set(xlim=(0, 35), xlabel="Eligible audience contacted (%)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde2e8", lw=0.5)
        ax.tick_params(length=2.5, width=0.6)
        ax.axvspan(
            phase.min() * 100, phase.max() * 100, color="#647080", alpha=0.45, lw=0
        )
    left.set(ylim=(0, 100), ylabel="Eventual openers reached (%)")
    left.set_title("(a)  Recall by sending budget", loc="left", fontsize=9)
    left.plot(x, full, color="#006962", lw=1.65, label="Full model")
    left.plot(x, base, color="#3e4b65", lw=1.4, ls="--", label="SAE–TS")
    left.legend(loc="lower right", frameon=False)
    right.set(ylim=(-1, 8), ylabel="Recall difference (percentage points)")
    right.set_title("(b)  Full model minus each ablation", loc="left", fontsize=9)
    right.axhline(0, color="#4d535a", lw=0.7)
    right.plot(
        x,
        full - feedback,
        color="#914700",
        ls="--",
        lw=1.4,
        label="Minus feedback only",
    )
    right.plot(x, full - scoring, color="#33599c", lw=1.55, label="Minus scoring only")
    right.legend(loc="upper right", frameon=False)
    fig.savefig(PAPER / "figures/recall.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(campaign_results, range(1, 11)))
    runs = pd.DataFrame([row for rows, _ in results for row in rows])
    report(runs)
    plot(np.mean([curves for _, curves in results], axis=0), runs.phase)
