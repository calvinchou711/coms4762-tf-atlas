"""Run the prespecified nine-state development comparison in PLAN.md, on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import rel_entr
from threadpoolctl import threadpool_limits
import torch

from analysis.train_models import fit_model, whiten_features
from .cohort import CLUSTERS, load, save

DIFF = [6, 7, 8]
SEEDS = (42, 43, 44)
DECAYS = (0.01, 0.1)
PRED = [f"p{c}" for c in CLUSTERS]


def split(folds, families, protocol, repeat, fold, *, inner_seed=None):
    """Permute groups and greedily place each in a currently smallest inner fold."""
    if (protocol not in ("family_disjoint", "matched_random") or len(folds) != len(families)
            or set(folds) != set(range(5)) or fold not in range(5)):
        raise ValueError("Expected an aligned, complete five-fold plan")
    outer = np.flatnonzero(folds != fold)
    query = np.flatnonzero(folds == fold)
    grouped = protocol == "family_disjoint"
    groups = families if grouped else np.arange(len(folds))
    if set(groups[outer]) & set(groups[query]):
        raise ValueError("Outer split leaks")
    if inner_seed is None:
        inner_seed = 4762 + 1000 * int(grouped) + 10 * repeat + fold
    rng = np.random.default_rng(inner_seed)
    blocks = rng.permutation(np.unique(groups[outer]))
    if not len(query) or len(blocks) < 4:
        raise ValueError("Too few groups")
    size = np.zeros(4, dtype=int)
    assignment = {}
    for block in blocks:
        index = int(size.argmin())
        size[index] += np.count_nonzero(groups[outer] == block)
        assignment[block] = index
    val_block = np.array([assignment[g] == 0 for g in groups[outer]])
    return outer[~val_block], outer[val_block], query


def design(features, families, train):
    x, records = {}, {}
    for field in ("esm2", "genept"):
        x[field], _, pca = whiten_features(features[field], train)
        records[field + "_variance_fraction"] = float(pca.explained_variance_ratio_.sum())
        records[field + "_components"] = pca.n_components_
    x["combined"] = np.hstack([x["esm2"], x["genept"]])
    known = np.unique(families[train])
    x["family"] = (families[:, None] == known).astype(np.float32)
    return x, records


def predict(x, train, val, query, yt, yv, seeds=SEEDS, decays=DECAYS):
    """Outcome arguments contain only the training and inner validation responses."""
    groups = [np.asarray(g) for g in (train, val, query)]
    joined = np.concatenate(groups)
    if (not seeds or not decays or not all(len(g) for g in groups)
            or joined.dtype.kind not in "iu" or len(set(joined)) != len(joined)
            or joined.min() < 0 or any(len(m) <= joined.max() for m in x.values())
            or yt.shape != (len(train), 9) or yv.shape != (len(val), 9)):
        raise ValueError("Need disjoint aligned fit, validation and query indices")
    prior = yt.mean(0)
    membership = x["family"]
    support = membership[train].sum(0)
    deviation = (membership[train].T @ (yt - prior)) / (support[:, None] + 10)
    predictions = {"training_mean": np.tile(prior, (len(query), 1)),
                   "family_shrink10": prior + membership[query] @ deviation}
    tuning = []
    for field, matrix in x.items():
        for hidden in ([0] if field == "family" else [0, 32]):
            name = f"{field}_{'mlp' if hidden else 'linear'}"
            candidates = []
            for decay in decays:
                models = []
                for seed in seeds:
                    net, info = fit_model(matrix[train], yt, matrix[val], yv,
                                          hidden, decay, seed, DIFF)
                    with torch.no_grad():
                        probs = torch.softmax(net(torch.as_tensor(matrix[query])), dim=1)
                    models.append((probs.numpy().astype(float), info["validation_cross_entropy"]))
                    tuning.append(dict(model=name, seed=seed, decay=decay,
                                       best_epoch=info["best_epoch"], epochs=info["epochs_run"],
                                       cross_entropy=info["validation_cross_entropy"],
                                       parameters=info["parameter_count"]))
                candidates.append((np.mean([m[1] for m in models]), decay,
                                   np.mean([m[0] for m in models], axis=0)))
            _, best_decay, pred = min(candidates, key=lambda c: c[:2])
            predictions[name] = pred / pred.sum(1, keepdims=True)
            for row in tuning[-len(seeds) * len(decays):]:
                row["selected"] = row["decay"] == best_decay
    return predictions, tuning


def losses(y, p):
    if (y.ndim != 2 or y.shape != p.shape or y.shape[1] != 9 or not len(y)
            or any(not np.isfinite(v).all() or (v < 0).any()
                   or not np.allclose(v.sum(1), 1, rtol=0, atol=1e-6) for v in [y, p])):
        raise ValueError("Invalid nine-state distribution")
    err = 100 * abs(y - p)
    return np.column_stack([err.mean(1), err[:, DIFF].mean(1),
                            rel_entr(y, np.maximum(p, 1e-12)).sum(1)])


def family_weights(families, draws=2000, seed=483):
    if not len(families) or draws < 1 or np.ndim(families) != 1:
        raise ValueError("Need family labels and a positive number of draws")
    blocks, inverse = np.unique(families, return_inverse=True)
    rng = np.random.default_rng(seed)
    n = len(blocks)
    weights = np.array([np.bincount(row, minlength=n)
                        for row in rng.integers(n, size=(draws, n))])[:, inverse]
    return weights / weights.sum(1, keepdims=True)


METRICS = ["mae_pp", "diff_mae_pp", "kl"]


def summarize(predictions, cohort, out):
    metrics, per_state, pairs = [], [], []
    w = family_weights(cohort.families)
    for (screen, protocol), data in predictions.groupby(["screen", "protocol"]):
        counts = getattr(cohort, screen)
        y = counts / counts.sum(1, keepdims=True)
        centered_ss = ((y - y.mean(0)) ** 2).sum(0)
        averaged = {}
        key = dict(screen=screen, protocol=protocol)
        for model, frame in data.groupby("model"):
            res = []
            per = []
            if set(frame.repeat) != ({0} if protocol == "family_disjoint" else {0, 1, 2}):
                raise ValueError("Missing or extra repeat")
            for repeat, z in frame.groupby("repeat"):
                z = z.sort_values("gene")
                np.testing.assert_array_equal(z.gene, cohort.genes)
                np.testing.assert_array_equal(z.fold, cohort.folds[protocol, repeat])
                p = z[PRED].to_numpy()
                res.append(losses(y, p))
                r2 = 1 - np.divide(((y - p) ** 2).sum(0), centered_ss,
                                   out=np.full(9, np.nan), where=centered_ss > 0)
                per.append(np.column_stack([100 * abs(y - p).mean(0), r2]))
                metrics.append(dict(**key, model=model, repeat=str(repeat),
                                    **dict(zip(METRICS, res[-1].mean(0)))))
            averaged[model] = np.mean(res, 0)
            metrics.append(dict(**key, model=model, repeat="mean",
                                **dict(zip(METRICS, averaged[model].mean(0)))))
            for state, (mae, r2) in enumerate(np.mean(per, 0)):
                per_state.append(dict(**key, model=model, state=state, mae_pp=mae, r2=r2,
                                      mean_target_pp=100 * y[:, state].mean()))
        for model in ("combined_mlp", "combined_linear", "esm2_mlp", "genept_mlp"):
            for ref in ("training_mean", "family_linear", "family_shrink10", "combined_linear"):
                if model == ref:
                    continue
                dif = averaged[model] - averaged[ref]
                ci = np.quantile(w @ dif, [0.025, 0.975], axis=0)
                for metric, point, (lo, hi) in zip(METRICS, dif.mean(0), ci.T):
                    pairs.append(dict(**key, model=model, reference=ref, metric=metric,
                                      delta=point, lower=lo, upper=hi, draws=len(w)))
    save(pd.DataFrame(metrics), out, "distribution_metrics.csv")
    save(pd.DataFrame(per_state), out, "distribution_per_state.csv")
    save(pd.DataFrame(pairs), out, "distribution_paired.csv")


def run(out, pilot):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cohort = load()
    tables, fitted, partition, stats = [], [], [], []
    for (protocol, repeat), folds in cohort.folds.items():
        for fold in range(5):
            meta = dict(protocol=protocol, repeat=int(repeat), fold=fold)
            tr, val, q = split(folds, cohort.families, protocol, repeat, fold)
            x, diag = design(cohort.features, cohort.families, tr)
            if protocol == "family_disjoint" and (x["family"][q].any() or x["family"][val].any()):
                raise ValueError("Unexpected familiar family")
            for role, idx in [("train", tr), ("validation", val), ("query", q)]:
                partition.append(pd.DataFrame(dict(**meta, gene=cohort.genes[idx], role=role)))
            stats.append(dict(**meta, training=len(tr), validation=len(val), query=len(q),
                              seen_query=int(x["family"][q].sum()), **diag))
            for screen in ["pooled", "primary"]:
                c = getattr(cohort, screen)
                pred, tuning = predict(x, tr, val, q, c[tr] / c[tr].sum(1, keepdims=True),
                                       c[val] / c[val].sum(1, keepdims=True))
                fitted.extend(dict(**meta, screen=screen, **t) for t in tuning)
                for model, p in pred.items():
                    losses(c[q] / c[q].sum(1, keepdims=True), p)
                    tables.append(pd.DataFrame(p, columns=PRED).assign(
                        **meta, screen=screen, model=model, gene=cohort.genes[q]))
            print(protocol, repeat, fold, len(tr), len(val), len(q), "checked", flush=True)
            if pilot:
                break
        if pilot:
            break
    predictions = pd.concat(tables, ignore_index=True)
    save(pd.concat(partition), out, "distribution_splits.csv.gz")
    save(pd.DataFrame(fitted), out, "distribution_tuning.csv.gz")
    save(pd.DataFrame(stats), out, "distribution_fit.csv")
    save(predictions, out, "distribution_predictions.csv.gz")
    if not pilot:
        summarize(predictions, cohort, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--pilot", action="store_true", help="One fold, saved in a separate directory")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output / "pilot" if args.pilot else args.output, args.pilot)
