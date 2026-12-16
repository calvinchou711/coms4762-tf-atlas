"""Decompose the fixed nine-state comparison by cluster and family.

These are post hoc summaries of development fits. Resample the *same* families
for the two splits so that differences in predictive gain have paired bounds.
The scores in one family can share training observations with those in another.
No interpretation as independent population sampling or new model fitting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import RESULTS, load, save
from .distribution import PRED, family_weights, losses


def matched_loss(cohort, frame, screen):
    observed = getattr(cohort, screen)
    y = observed / observed.sum(1, keepdims=True)
    value = {}
    for protocol in ("matched_random", "family_disjoint"):
        temp = frame[frame.protocol.eq(protocol) & frame.screen.eq(screen)]
        errors = {}
        for model in ("combined_mlp", "training_mean", "family_linear"):
            by_repeat = {}
            for r, z in temp[temp.model.eq(model)].groupby("repeat"):
                part = z.sort_values("gene")
                np.testing.assert_array_equal(cohort.genes, part.gene)
                np.testing.assert_array_equal(cohort.folds[protocol, r], part.fold)
                pred = part[PRED].to_numpy(float)
                losses(y, pred)
                by_repeat[r] = 100 * np.abs(y - pred)
            if set(by_repeat) != ({0} if protocol == "family_disjoint" else {0, 1, 2}):
                raise ValueError("Incomplete fit series")
            errors[model] = np.mean(list(by_repeat.values()), axis=0)
        value[protocol] = errors
    return value


def main(inputs=RESULTS, out=RESULTS):
    score = pd.read_csv(inputs / "distribution_predictions.csv.gz", float_precision="round_trip")
    data = load()
    weights = family_weights(data.families)
    records, blocks = [], []
    delta_table = pd.read_csv(inputs / "distribution_paired.csv")
    for screen in ("pooled", "primary"):
        estimates = matched_loss(data, score, screen)
        for ref in ("training_mean", "family_linear"):
            # Positive gain means the joint MLP reduces absolute error.
            gains = {name: v[ref] - v["combined_mlp"] for name, v in estimates.items()}
            gains["gene_minus_family"] = gains["matched_random"] - gains["family_disjoint"]
            for name, x in gains.items():
                meta = dict(screen=screen, reference=ref, comparison=name)
                components = {str(c): [c] for c in range(9)}
                components.update({"0-5": slice(0, 6), "6-8": slice(6, 9), "0-8": slice(0, 9)})
                for key, idx in components.items():
                    change = x[:, idx].mean(1)
                    by_f = pd.Series(change).groupby(data.families).agg(["sum", "size", "mean"])
                    loo = (change.sum() - by_f["sum"]) / (len(change) - by_f["size"])
                    lower, upper = np.quantile(weights @ change, [.025, .975])
                    records.append(dict(**meta, states=key, gain_pp=change.mean(),
                                        lower=lower, upper=upper, equal_family=by_f["mean"].mean(),
                                        leave_one_out_min=loo.min(), leave_one_out_max=loo.max()))
                    if key == "6-8":
                        for f, t in by_f.iterrows():
                            blocks.append(dict(**meta, family=f, genes=int(t["size"]), gain_pp=t["mean"],
                                               contribution_pp=t["sum"] / len(change), excluded_pp=loo[f]))
                    if name in estimates and key in ("6-8", "0-8"):
                        kind = "mae_pp" if key == "0-8" else "diff_mae_pp"
                        mask = (delta_table.model.eq("combined_mlp") & delta_table.screen.eq(screen)
                                & delta_table.reference.eq(ref) & delta_table.protocol.eq(name)
                                & delta_table.metric.eq(kind))
                        row = delta_table[mask].iloc[0]
                        np.testing.assert_allclose([change.mean(), lower, upper],
                                                   [-row.delta, -row.upper, -row.lower], atol=1e-12, rtol=0)
    table = pd.DataFrame(records)
    save(table, out, "distribution_effects.csv")
    save(pd.DataFrame(blocks), out, "distribution_families.csv")
    print(table.query("reference=='training_mean' and states in ['6','7','8','6-8']").round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    a = parser.parse_args()
    main(a.input, a.output)
