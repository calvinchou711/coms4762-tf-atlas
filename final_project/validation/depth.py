"""Detection examples conditional on a fixed reference and the archived BH line.

These computations do not assign hit labels. The binomial model treats cells
as independent draws purely to illustrate finite sampling, with fixed reference
counts and a fixed significance cutoff. Neither assumption gives assay power.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, hypergeom

from .cohort import FINAL, ROOT, context, counts, identities, save, save_json
from .selection import rescue


def min_counts(n, control_hits=141, control_n=2000, cutoff=0.05 * 22 / 774):
    """Smallest observed k passing both the fixed line and corrected odds ratio."""
    if (any(not isinstance(v, (int, np.integer)) or isinstance(v, bool)
            for v in (n, control_hits, control_n))
            or not 0 < control_hits < control_n or not 0 < cutoff < 1 or n < 1):
        raise ValueError("Invalid depth, controls or cutoff")
    k = np.arange(n + 1)
    p = hypergeom.sf(k - 1, n + control_n, k + control_hits, n)
    odds = (k + 0.5) / (n - k + 0.5) * (control_n - control_hits + 0.5) / (control_hits + 0.5)
    valid = np.flatnonzero((p < cutoff) & (odds >= 2))
    return int(valid[0]) if len(valid) else n + 1


def conditional_examples():
    rows = []
    for n in (20, 26, 50, 79, 100, 120, 200, 235, 236, 300, 492, 500, 1000):
        minimum = min_counts(n)
        for relative_odds in [1.0, 1.5, 2.0, 2.5, 3.0]:
            rate = relative_odds * 141 / (1859 + relative_odds * 141)
            rows.append(dict(depth=n, odds_ratio=relative_odds, rate=rate, minimum=minimum,
                             expected_count=n * rate, tail=binom.sf(minimum - 1, n, rate)))
    return pd.DataFrame(rows)


def rounding_examples():
    """First n at which a specified integer approximation passes, not a power floor."""
    result = {}
    for odds in [2.0, 2.5]:
        rate = odds * 141 / (1859 + odds * 141)
        row = {}
        for n in range(20, 1001):
            k = min_counts(n)
            for label, fun in (("floor", np.floor), ("nearest", np.rint)):
                if fun(n * rate) >= k and label not in row:
                    row[label] = n
            if len(row) == 2:
                break
        result[str(odds)] = row
    return result


def transformed_constant(p, multiplier):
    if (p.ndim != 2 or not len(p) or p.shape[1] != 9 or not np.allclose(p.sum(1), 1)
            or (p < 0).any() or not np.isfinite(multiplier) or multiplier <= 0):
        raise ValueError("Invalid distribution or multiplier")
    w = np.where(np.arange(9) >= 6, multiplier, 1)
    adjusted = (p * w) / (p @ w)[:, None]
    untilted = adjusted.mean(0) / w
    return untilted / untilted.sum()


def main(out):
    ctrl = pd.read_csv(ROOT / "data/processed/control_cluster_counts.csv", index_col=0)
    np.testing.assert_array_equal([ctrl.to_numpy().sum(), *ctrl.sum().values[6:]], [2000, 141, 7, 3])
    # Only aggregate discovery counts are needed from the historical testing family.
    old = context()
    if (old["tests"], old["below_005"]) != (774, 22):
        raise ValueError("Archived testing family changed")
    examples = conditional_examples()
    stats = {"tests": old["tests"], "below_005": 22, "fixed_line": 0.05 * 22 / old["tests"],
             "first_passing_rounded_expectation": rounding_examples(),
             # Already reported 8/26 example. The stand-alone adjusted p-value
             # would require the entire ordered set of 177 p-values.
             "example_8_of_26_bonferroni_177": float(hypergeom.sf(7, 2026, 149, 26) * 177),
             "primary_5_of_50_at_006": float(binom.sf(4, 50, 0.06))}
    for roster in ("primary", "family", "rescue"):
        genes, quarantine, _ = identities(roster)
        pooled, primary = counts(genes, quarantine)
        if roster == "rescue":
            r, _, _, _ = rescue()
            np.testing.assert_array_equal(r.index, genes)
            n = (pooled - primary).sum(1)
            stats[roster] = {name: float(np.median(n[r.c6_hit == label]))
                             for name, label in (("hit_median", 1), ("nonhit_median", 0))}
        else:
            n = primary.sum(1)
            stats[roster] = {"min_depth": int(n.min()), "max_depth": int(n.max()),
                             "median_depth": float(np.median(n)), "variance_ratio": n.max() / n.min()}
        if roster == "family":
            p = pooled / pooled.sum(1, keepdims=True)
            stats["development_constant_mass"] = {
                f"{k}x": float(transformed_constant(p, k)[6:].sum()) for k in [1, 2, 4]}

    # Recover the published changes from scalar summaries alone.
    model = pd.read_csv(FINAL / "reweight/test_metrics.csv", index_col="arm")
    const = pd.read_csv(FINAL / "reweight/constant_controls.csv", index_col="arm")
    stats["historical_constant_fraction_of_reduction"] = {
        f"{k}x_{metric}": (const.loc["constant_1x", metric] - const.loc[f"constant_{k}x", metric])
            / (model.loc["1x", metric] - model.loc[f"{k}x", metric])
        for k in [2, 4] for metric in ("diff_mae", "mae")}
    save(examples, out, "detection_examples.csv")
    save_json(stats, out, "depth_summary.json")
    print(stats)
    print(examples[examples.odds_ratio == 2].round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    main(parser.parse_args().output)
