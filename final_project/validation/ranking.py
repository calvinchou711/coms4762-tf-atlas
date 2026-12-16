"""Matched development-only checks of intercepts, weights and family effects."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from final_project.gcp_nextgen.dev_benchmarks import topk_hits
from final_project.rebuilt_paper.analysis.ap_metrics import ci, random_ap, weighted_ap, weights
from final_project.rebuilt_paper.analysis.matched_refit import standardize, validate_split
from .cohort import RESULTS, SAVED, checked, load, save, save_json


def cosine_similarity(views, fit, query):
    """Mean cosine similarity to the fit genes, standardized within the fit."""
    if not views or any(len(view) != len(views[0]) for view in views):
        raise ValueError("Expected one or more features")
    validate_split(fit, query, len(views[0]))
    rows = np.r_[fit, query]
    similarity = 0.0
    for view in views:
        x = standardize(view, fit)[rows]
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        similarity += x @ x[: len(fit)].T / len(views)
    return similarity


def fit_kernel(views, fit, query):
    """Quadratic kernel used in the three-input baseline, before centering."""
    return ((1 + cosine_similarity(views, fit, query)) / 2) ** 2


def weighted_fit(kernel, targets, w, penalty=0.2):
    """Weighted squared error with unpenalized intercept and penalty on RKHS norm."""
    n = len(targets)
    if (w.shape != (n,) or not len(w) or (w <= 0).any() or not np.isfinite(w).all()
            or not np.isfinite(w.sum()) or kernel.ndim != 2 or targets.ndim not in (1, 2)
            or kernel.shape[1] != n or len(kernel) <= n or not np.isfinite(kernel).all()
            or not np.allclose(kernel[:n], kernel[:n].T, rtol=1e-7, atol=1e-10)
            or not np.isfinite(targets).all() or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Invalid weights, targets, kernel or penalty")
    prob = w / w.sum()
    col = prob @ kernel[:n]
    centered = kernel - col - (kernel @ prob)[:, None] + col @ prob
    mean = prob @ targets
    beta = solve(centered[:n] + np.diag(penalty / w), targets - mean, assume_a="pos")
    return mean + centered[n:] @ beta, mean


def check_roles(labels, fit, q, targets):
    validate_split(fit, q, len(labels))
    if (targets.ndim != 2 or len(labels) != len(targets) or pd.isna(labels).any()
            or not np.isfinite(targets[fit]).all()):
        raise ValueError("Inconsistent labels or incomplete training outcomes")


def family_ridge(family, fit, q, targets):
    """Exact one-hot ridge intercept with penalty 10, distinct from the empirical mean."""
    check_roles(family, fit, q, targets)
    fit_names, indices, n = np.unique(family[fit], return_inverse=True, return_counts=True)
    means = np.vstack([targets[fit[indices == i]].mean(0) for i in range(len(n))])
    shrink = n / (n + 10)
    mu = np.average(means, axis=0, weights=shrink)
    return mu + (family[q, None] == fit_names) @ (shrink[:, None] * (means - mu)), mu


def prefix(genes, fit, q, targets):
    check_roles(genes, fit, q, targets)
    if len(set(genes)) != len(genes):
        raise ValueError("Duplicate symbols")
    mean = targets[fit].mean(0)
    labels = pd.Index(genes).str[:3]
    pred = pd.DataFrame(targets[fit]).groupby(labels[fit]).mean().reindex(labels[q])
    return pred.fillna(pd.Series(mean)).to_numpy(), mean


def percentile(scores):
    # Mid-distribution ranks make every constant fold exactly 0.5, even at unequal sizes.
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Missing or nonfinite scores")
    return (rankdata(scores, axis=0, method="average") - 0.5) / len(scores)


def score(y, pred):
    if (y.ndim != 2 or y.shape[1] != 2 or not len(y) or pred.shape != y.shape
            or not np.isfinite(pred).all() or not np.isfinite(y).all()
            or (y < 0).any() or (y > 1).any()):
        raise ValueError("Incomplete scores")
    hit = y >= 0.1
    points = [ap(h, s) for h, s in zip(hit.T, pred.T)]
    top = [topk_hits(h, s) for h, s in zip(hit.T, pred.T)]
    return dict(ap6=points[0], ap7=points[1], macro_ap=np.mean(points),
                top20_6=top[0], top20_7=top[1])


def family_tuning_sensitivity(data):
    """Reselect the primary kernel in family-grouped inner folds on the same outer split."""
    views = list(data.features.values())
    y = data.primary[:, 6:8] / data.primary.sum(axis=1, keepdims=True)
    outer = data.folds["family_disjoint", 0]
    penalties = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 50, 100)
    grid = [(degree, penalty) for degree in (1, 2) for penalty in penalties]
    predictions = {name: np.full_like(y, np.nan) for name in ("grouped_narrow", "grouped_wide")}
    choices = {name: [] for name in predictions}
    for fold in np.unique(outer):
        train, query = np.flatnonzero(outer != fold), np.flatnonzero(outer == fold)
        if set(data.families[train]) & set(data.families[query]):
            raise ValueError("Overlapping outer families")
        inner = np.full((len(grid), len(train), 2), np.nan)
        groups = data.families[train]
        for fit_local, val_local in GroupKFold(n_splits=3).split(train, groups=groups):
            fit, val = train[fit_local], train[val_local]
            if set(groups[fit_local]) & set(groups[val_local]):
                raise ValueError("Overlapping inner families")
            similarity = cosine_similarity(views, fit, val)
            kernels = {1: similarity, 2: ((1 + similarity) / 2) ** 2}
            weights = np.ones(len(fit))
            for j, (degree, penalty) in enumerate(grid):
                inner[j, val_local], _ = weighted_fit(kernels[degree], y[fit], weights, penalty)
        objective = [score(y[train], pred)["macro_ap"] for pred in inner]
        similarity = cosine_similarity(views, train, query)
        kernels = {1: similarity, 2: ((1 + similarity) / 2) ** 2}
        for name, max_penalty in [("grouped_narrow", 0.5), ("grouped_wide", 100)]:
            chosen = max((j for j, (_, penalty) in enumerate(grid) if penalty <= max_penalty),
                         key=lambda j: (objective[j], grid[j][1], -grid[j][0]))
            degree, penalty = grid[chosen]
            choices[name].append([int(fold), degree, penalty])
            predictions[name][query], _ = weighted_fit(
                kernels[degree], y[train], np.ones(len(train)), penalty
            )
    return {name: {**score(y, pred), "choices": choices[name]} for name, pred in predictions.items()}


def rescue_pooling_sensitivity():
    """Rescore existing rescue family-fold predictions by within-fold midranks."""
    path = checked(RESULTS / "transfer_scores.csv.gz",
                   "ea88616de4245c433ed675be3e5b0b2e3390807002d425c827bff2af8a4c4597")
    columns = ["primary_family", "primary_KRR", "primary_MKL", "rescue_nested"]
    frame = pd.read_csv(path, float_precision="round_trip").query("panel=='b_rescue' and pooling=='raw'")
    if len(frame) != 141 or frame.gene.nunique() != 141 or frame.hit.sum() != 16:
        raise ValueError("Unexpected rescue family comparison")
    midranks = frame.groupby("fold")[columns].transform(lambda s: (s.rank() - 0.5) / len(s))
    return {name: {"raw": ap(frame.hit, frame[name]), "midrank": ap(frame.hit, midranks[name])}
            for name in columns}


def splits(data):
    baseline = pd.read_csv(checked(SAVED / "regime_b_baseline_oof.csv.gz",
                                   "c25e52c479ce89988e3220ce0f1f95bbd7489a779306ca0ecb124b60098964fe"),
                           float_precision="round_trip")
    for (scheme, r), folds in data.folds.items():
        d = data.scores
        k = d[(d.protocol == scheme) & (d.repeat == r) & (d.model == "krr_3mod")].sort_values("gene")
        yield scheme, r, folds, k[["pred6", "pred7"]].to_numpy()
    for benchmark, protocol, n_folds in (
        ("b_family5", "family_inner", 5), ("b_lofo", "leave_one_family", len(set(data.families)))
    ):
        z = baseline[(baseline.benchmark == benchmark) & (baseline.model == "krr_3mod_b0")].sort_values("gene")
        np.testing.assert_array_equal(z.gene, data.genes)
        if z.fold.nunique() != n_folds or z.groupby(data.families).fold.nunique().max() != 1:
            raise ValueError("Invalid family holdout predictions")
        yield protocol, 0, z.fold.to_numpy(), z[["pred6", "pred7"]].to_numpy()


def run(out):
    data = load()
    depth = data.primary.sum(1)
    y = data.primary[:, 6:8] / depth[:, None]
    hit = y >= 0.1
    summary = {"genes": len(y), "hits": hit.sum(0).tolist(),
               "constant": hit.mean(0).tolist(),
               "random_order": [random_ap(len(y), int(n)) for n in hit.sum(0)]}
    records, diagnostics, all_scores = [], [], []
    for scheme, r, folds, pred in splits(data):
        methods = {}
        meta = dict(protocol=scheme, repeat=int(r))
        for k in np.unique(folds):
            fit, q = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
            validate_split(fit, q, len(y))
            mu = y[fit].mean(0)
            family_pred, intercept = family_ridge(data.families, fit, q, y)
            if scheme != "matched_random":
                np.testing.assert_array_equal(family_pred, np.tile(intercept, (len(q), 1)))
            diagnostics.append(dict(**meta, fold=k, genes=len(q), hits6=hit[q, 0].sum(),
                                    hits7=hit[q, 1].sum(), mean6=mu[0], mean7=mu[1],
                                    family6=intercept[0], family7=intercept[1]))
            candidates = {
                "mean": (np.tile(mu, (len(q), 1)), mu),
                "family_ridge": (family_pred, intercept),
                "KRR": (pred[q], mu),
                "prefix3": prefix(data.genes, fit, q, y),
            }
            if scheme in ("matched_random", "family_disjoint"):
                gram = fit_kernel(list(data.features.values()), fit, q)
                w = depth[fit] / (depth[fit] + 100)
                for tag, weight in [("equal", np.ones(len(fit))), ("depth", w),
                                    ("normalized_depth", w / w.mean())]:
                    candidates["fixed_" + tag] = weighted_fit(gram, y[fit], weight)
            for model, (s, base) in candidates.items():
                train_sd = y[fit].std(0)
                if (train_sd <= 0).any():
                    raise ValueError("Cannot scale by constant training outcome")
                for pool, values in [("raw", s), ("margin", s - base),
                                     ("train_z", (s - base) / train_sd),
                                     ("pct_historical", rankdata(s, axis=0) / len(q)),
                                     ("midrank", percentile(s))]:
                    methods.setdefault((model, pool), np.full_like(y, np.nan))[q] = values
        for (model, pool), s in methods.items():
            records.append(dict(**meta, model=model, pooling=pool, **score(y, s)))
            all_scores.append(pd.DataFrame(dict(**meta, model=model, pooling=pool, gene=data.genes,
                                                fold=folds, pred6=s[:, 0], pred7=s[:, 1])))
    frame = pd.DataFrame(records)
    save(frame, out, "primary_ranking.csv")
    save(pd.concat(all_scores), out, "primary_scores.csv.gz")
    save(pd.DataFrame(diagnostics), out, "primary_folds.csv")
    save_json(summary, out, "primary_reference.json")
    print(summary)
    print(frame.groupby(["protocol", "pooling", "model"]).macro_ap.mean().unstack().round(4).to_string())
    uncertainty(pd.concat(all_scores), data, hit, out)


def uncertainty(scores, data, hit, out):
    """Conditional family draws shared across methods, endpoints and repeats."""
    w = weights(data.families, seed=709)
    total_draws = len(w)
    w = w[((w @ hit) > 0).all(1)]
    # A row of unit weights also gives the original estimate. Keep the same
    # retained family draws in the same order for both protocols and endpoints.
    point_and_draws = np.vstack((np.ones((1, len(data.genes)), dtype=w.dtype), w))
    rows = []
    pairs = {}
    repeats = {"matched_random": {0, 1, 2}, "family_disjoint": {0}}
    for (protocol, pool), s in scores.groupby(["protocol", "pooling"]):
        result = {}
        for model, t in s.groupby("model"):
            boot = []
            if protocol in repeats and set(t.repeat) != repeats[protocol]:
                raise ValueError("Incomplete repeated ranking scores")
            for _, z in t.groupby("repeat"):
                np.testing.assert_array_equal(z.gene, data.genes)
                boot.extend(
                    weighted_ap(hit[:, j], z[col], point_and_draws)
                    for j, col in enumerate(["pred6", "pred7"])
                )
            aggregate = np.mean(boot, axis=0)
            result[model] = aggregate[1:]
            if protocol in repeats:
                pairs.setdefault((model, pool), {})[protocol] = aggregate
        for a, b in [
            ("KRR", "prefix3"),
            ("KRR", "family_ridge"),
            ("fixed_depth", "fixed_equal"),
            ("fixed_normalized_depth", "fixed_equal"),
        ]:
            if a in result and b in result:
                lo, hi = ci(result[a] - result[b])
                rows.append(
                    dict(
                        protocol=protocol,
                        pooling=pool,
                        model=a,
                        reference=b,
                        low=lo,
                        high=hi,
                        valid=len(w),
                    )
                )
    gaps = []
    for (model, pool), pair in sorted(pairs.items()):
        if set(pair) != set(repeats):
            raise ValueError("Unpaired ranking protocols")
        gene, family = pair["matched_random"], pair["family_disjoint"]
        # Average repetitions before subtraction. Never treat the three
        # random partitions as three independent samples of development genes.
        delta = gene - family
        lo, hi = ci(delta[1:])
        gaps.append(
            dict(
                model=model,
                pooling=pool,
                gene_ap=gene[0],
                family_ap=family[0],
                gene_minus_family=delta[0],
                low=lo,
                high=hi,
                draws=total_draws,
                valid=len(w),
            )
        )
    if not gaps:
        raise ValueError("Missing paired split comparison")
    save(pd.DataFrame(rows), out, "primary_ranking_paired.csv")
    save(pd.DataFrame(gaps), out, "primary_split_gaps.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--review-sensitivity", action="store_true",
                        help="Print grouped primary kernel tuning and rescored rescue AP")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.review_sensitivity:
            print("Primary grouped tuning", family_tuning_sensitivity(load()))
            print("Rescue fold pooling", rescue_pooling_sensitivity())
        else:
            run(args.output)
