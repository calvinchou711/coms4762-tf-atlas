"""Rank primary hits on the exact inner training sets of the nine-state experiment."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from final_project.rebuilt_paper.analysis.ap_metrics import ci, weighted_ap, weights
from .cohort import RESULTS, load, save
from .distribution import split
from .ranking import family_ridge, fit_kernel, prefix, score, weighted_fit

FIXED = ["family_ridge", "prefix3", "fixed_2", "fixed_3"]
NETWORKS = ["esm2_linear", "esm2_mlp", "genept_linear", "genept_mlp", "combined_linear",
            "combined_mlp", "family_linear", "family_shrink10", "training_mean"]


def predict_controls(data, tr, q, truth):
    """Fit controls on the exact sets used by the MLP, excluding inner validation."""
    views = [data.features[k] for k in ("esm2", "genept", "esmc")]
    pred = {"family_ridge": family_ridge(data.families, tr, q, truth)[0],
            "prefix3": prefix(data.genes, tr, q, truth)[0]}
    for n in (2, 3):
        kernel = fit_kernel(views[:n], tr, q)
        pred[f"fixed_{n}"] = weighted_fit(kernel, truth[tr], np.ones(len(tr)))[0]
    return pred


def get_scores(data, inputs, pilot):
    p = pd.read_csv(inputs / "distribution_predictions.csv.gz", float_precision="round_trip")
    p = p[p.screen.eq("primary")]
    rosters = pd.read_csv(inputs / "distribution_splits.csv.gz")
    if len(p) != 4 * len(data.genes) * len(NETWORKS) or set(p.model) != set(NETWORKS):
        raise ValueError("Missing nine-state fits")
    truth = data.primary[:, 6:8] / data.primary.sum(1)[:, None]
    for (protocol, repeat), folds in data.folds.items():
        group = p[p.protocol.eq(protocol) & p.repeat.eq(repeat)]
        predictions = {m: np.full_like(truth, np.nan) for m in FIXED}
        for m, z in group.groupby("model"):
            z = z.sort_values("gene")
            np.testing.assert_array_equal(z.gene, data.genes)
            np.testing.assert_array_equal(z.fold, folds)
            predictions[m] = z[["p6", "p7"]].to_numpy()
        for f in range(5):
            tr, val, q = split(folds, data.families, protocol, repeat, f)
            assignments = rosters[rosters.protocol.eq(protocol) & rosters.repeat.eq(repeat) &
                                  rosters.fold.eq(f)]
            for role, ix in (("train", tr), ("validation", val), ("query", q)):
                np.testing.assert_array_equal(assignments.gene[assignments.role.eq(role)], data.genes[ix])
            np.testing.assert_allclose(predictions["training_mean"][q],
                                       np.tile(truth[tr].mean(0), (len(q), 1)), atol=1e-14, rtol=0)
            for model, pred in predict_controls(data, tr, q, truth).items():
                if pred.shape != (len(q), 2) or not np.isfinite(pred).all():
                    raise ValueError("Invalid control scores")
                predictions[model][q] = pred
            if pilot:
                print(protocol, repeat, f, len(tr), len(val), len(q), "all 13 checked")
                return
        yield protocol, repeat, folds, predictions


def summarize(data, inputs, out, pilot=False):
    y = data.primary[:, 6:8] / data.primary.sum(1)[:, None]
    h = y >= .10
    w = weights(data.families, seed=709)
    n = w @ h
    w = w[((n > 0) & (n < w.sum(1, keepdims=True))).all(1)]
    records, bootstrap, predictions = [], {}, []
    for protocol, repeat, folds, models in get_scores(data, inputs, pilot):
        for m, pred in models.items():
            predictions.append(pd.DataFrame(dict(protocol=protocol, repeat=repeat, fold=folds,
                                                  gene=data.genes, model=m, pred6=pred[:, 0], pred7=pred[:, 1])))
            for method, s in [("raw", pred), ("train_centered", pred - models["training_mean"])]:
                scores = score(y, s)
                for j, c in enumerate([6, 7]):
                    scores[f"rho{c}"] = (spearmanr(y[:, j], s[:, j]).statistic
                                        if np.ptp(s[:, j]) else np.nan)
                records.append(dict(protocol=protocol, repeat=repeat, model=m, pooling=method, **scores))
                boot = np.mean([weighted_ap(h[:, j], s[:, j], w) for j in [0, 1]], axis=0)
                bootstrap.setdefault((protocol, m, method), []).append(boot)
    if pilot:
        return
    records = pd.DataFrame(records)
    groups = records.groupby(["protocol", "model", "pooling"]).mean(numeric_only=True)
    pairs = []
    for method in ["raw", "train_centered"]:
        contrasts = [(("matched_random", m, method), ("family_disjoint", m, method))
                     for m in FIXED + NETWORKS]
        for protocol in ("matched_random", "family_disjoint"):
            contrasts.extend(((protocol, "combined_mlp", method), (protocol, ref, method)) for ref in FIXED)
        for a, b in contrasts:
            lo, hi = ci(np.mean(bootstrap[a], 0) - np.mean(bootstrap[b], 0))
            pairs.append(dict(pooling=method, protocol=a[0], model=a[1], ref_protocol=b[0], ref_model=b[1],
                              ap_delta=groups.loc[a, "macro_ap"] - groups.loc[b, "macro_ap"],
                              lower=lo, upper=hi, valid=len(w)))
    save(records, out, "bridge.csv")
    save(pd.concat(predictions), out, "bridge_predictions.csv.gz")
    save(pd.DataFrame(pairs), out, "bridge_paired.csv")
    print(groups.xs("raw", level="pooling").drop(columns="repeat").round(4).to_string())
    print(pd.DataFrame(pairs).query("pooling == 'raw' and model == 'combined_mlp'").round(4).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    p.add_argument("--input", type=Path, default=RESULTS)
    p.add_argument("--pilot", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        summarize(load(), args.input, args.output, args.pilot)
