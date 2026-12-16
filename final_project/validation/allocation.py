"""Paired sensitivity to twelve fixed allocations of 43 families. See ALLOCATION_PLAN.md."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from final_project.rebuilt_paper.analysis.allocations import generate, query_seed
from .cohort import SAVED, checked, load, save
from .distribution import METRICS, PRED, design, family_weights, losses, predict, split

METHODS = (
    "combined_mlp",
    "combined_linear",
    "family_linear",
    "training_mean",
    "family_shrink10",
)
SCREENS = ("pooled", "primary")
GENE = "matched_random"
FAMILY = "family_disjoint"
DESIGNS = (GENE, FAMILY)
REPEATS = 12


def plans(data):
    original = data.folds[FAMILY, 0]
    old = pd.read_csv(
        checked(
            SAVED.parent / "refit/stable/allocation_predictions.csv.gz",
            "812e66720b61d419858b799b73b04c11f51f00461a168b75577d6546180c1341",
        ),
        usecols=["allocation", "fold", "gene", "family"],
    )
    if len(old) != REPEATS * len(original):
        raise ValueError("Unexpected number of historical allocations")
    for k, folds in generate(data.families, original, target=REPEATS):
        r = old[old.allocation == k].sort_values("gene")
        np.testing.assert_array_equal(r.gene, data.genes)
        np.testing.assert_array_equal(r.family, data.families)
        np.testing.assert_array_equal(r.fold, folds)
        random_ids = np.random.default_rng(476200 + k).permutation(len(folds))
        specs = []
        for fold in range(5):
            seed = query_seed(data.genes[folds == fold], 742)
            roles = split(folds, data.families, FAMILY, k, fold, inner_seed=seed)
            random_roles = tuple(np.sort(random_ids[i]) for i in roles)
            for group, shuffled in zip(roles, random_roles, strict=True):
                if len(group) != len(shuffled):
                    raise ValueError("Unequal sizes")
            specs.append((k, fold, seed, {FAMILY: roles, GENE: random_roles}))
        for name in DESIGNS:
            queries = []
            for _, _, _, roles in specs:
                np.testing.assert_array_equal(
                    np.sort(np.concatenate(roles[name])), np.arange(len(folds))
                )
                queries.extend(roles[name][-1])
            np.testing.assert_array_equal(np.sort(queries), np.arange(len(folds)))
        yield from specs


def fit(data, training, validation, query):
    features, diag = design(data.features, data.families, training)
    x = {k: features[k] for k in ("combined", "family")}
    info = {**diag, "seen_queries": int(x["family"][query].sum())}
    scores, tuning = {}, []
    for screen in SCREENS:
        y = getattr(data, screen)
        train, valid = [
            y[rows] / y[rows].sum(1, keepdims=True) for rows in [training, validation]
        ]
        pred, tuned = predict(x, training, validation, query, train, valid)
        if (
            set(pred) != set(METHODS)
            or len(tuned) != 18
            or sum(row["selected"] for row in tuned) != 9
        ):
            raise ValueError("Incorrect method or tuning grid")
        for model, probs in pred.items():
            scores[screen, model] = probs
        tuning.extend(dict(screen=screen, **row) for row in tuned)
    return scores, tuning, info


def refit(data, pilot=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cache = {}
    predictions, roles, tuning, designs = [], [], [], []
    for k, fold, seed, plans_for_pair in plans(data):
        for name in DESIGNS:
            train, val, q = plans_for_pair[name]
            key = tuple(tuple(row) for row in [train, val, q])
            if key not in cache:
                scores, candidates, info = fit(data, train, val, q)
                ident = len(cache)
                cache[key] = ident, scores, info
                tuning.extend(dict(fit=ident, **row) for row in candidates)
            ident, scores, info = cache[key]
            if name == FAMILY and info["seen_queries"] != 0:
                raise ValueError("Leakage across family folds")
            meta = dict(allocation=k, fold=fold, protocol=name, fit=ident)
            designs.append(
                dict(
                    **meta,
                    inner_seed=seed,
                    permutation=476200 + k if name == GENE else 0,
                    training=len(train),
                    validation=len(val),
                    query=len(q),
                    **info,
                )
            )
            for role, idx in zip(
                ["train", "validation", "query"], [train, val, q], strict=True
            ):
                roles.append(
                    pd.DataFrame(dict(**meta, gene=data.genes[idx], role=role))
                )
            for (screen, model), p in scores.items():
                predictions.append(
                    pd.DataFrame(p, columns=PRED).assign(
                        **meta, screen=screen, model=model, gene=data.genes[q]
                    )
                )
        print(
            "Checked paired allocation",
            k,
            "fold",
            fold,
            "with",
            len(cache),
            "distinct role sets",
            flush=True,
        )
        if pilot:
            break
    return (
        pd.concat(predictions, ignore_index=True),
        pd.concat(roles, ignore_index=True),
        pd.DataFrame(tuning),
        pd.DataFrame(designs),
    )


def summarize(data, scores):
    stats, paired = [], []
    weights = family_weights(data.families)
    for screen in SCREENS:
        y = getattr(data, screen)
        truth = y / y.sum(1, keepdims=True)
        saved = {}
        for (name, k, model), sub in scores[scores.screen == screen].groupby(
            ["protocol", "allocation", "model"]
        ):
            table = sub.sort_values("gene")
            np.testing.assert_array_equal(table.gene, data.genes)
            loss = losses(truth, table[PRED].to_numpy())
            saved[name, k, model] = loss
            stats.append(
                dict(
                    protocol=name,
                    allocation=k,
                    screen=screen,
                    model=model,
                    **dict(zip(METRICS, loss.mean(0), strict=True)),
                )
            )
        if len(saved) != len(DESIGNS) * REPEATS * len(METHODS):
            raise ValueError("Incomplete allocation grid")
        for model in METHODS:
            for ref in (
                ["training_mean", "family_linear"]
                if model == "combined_mlp"
                else ["training_mean"]
            ):
                if model == ref:
                    continue
                gains = {}
                for name in DESIGNS:
                    gains[name] = np.stack(
                        [
                            saved[name, k, ref] - saved[name, k, model]
                            for k in range(1, REPEATS + 1)
                        ]
                    )
                gains["gene_minus_family"] = gains[GENE] - gains[FAMILY]
                for comparison, v in gains.items():
                    for j, metric in enumerate(METRICS):
                        deltas = v[:, :, j].mean(1)
                        mean_by_gene = v[:, :, j].mean(0)
                        low, high = np.quantile(weights @ mean_by_gene, [0.025, 0.975])
                        paired.append(
                            dict(
                                screen=screen,
                                model=model,
                                reference=ref,
                                metric=metric,
                                comparison=comparison,
                                gain=deltas.mean(),
                                minimum=deltas.min(),
                                maximum=deltas.max(),
                                positive=int((deltas > 0).sum()),
                                allocations=REPEATS,
                                lower=low,
                                upper=high,
                            )
                        )
    return pd.DataFrame(stats), pd.DataFrame(paired)


def run(directory, pilot):
    data = load()
    pred, roles, tuning, design = refit(data, pilot)
    for name, df in [
        ("predictions.csv.gz", pred),
        ("roles.csv.gz", roles),
        ("tuning.csv.gz", tuning),
        ("design.csv", design),
    ]:
        save(df, directory, "allocation_" + name)
    if pilot:
        for (screen, ident, model), g in pred.groupby(["screen", "fit", "model"]):
            fit = roles[roles.fit == ident]
            ids = pd.Index(data.genes).get_indexer(fit.gene[fit.role == "train"])
            c = getattr(data, screen)
            truth = c / c.sum(1, keepdims=True)
            p = g[PRED].to_numpy()
            q = pd.Index(data.genes).get_indexer(g.gene)
            if min(np.r_[ids, q]) < 0 or np.intersect1d(q, ids).size:
                raise ValueError("Missing genes or overlapping roles")
            losses(truth[q], p)
            if model == "training_mean":
                np.testing.assert_allclose(
                    p, np.tile(truth[ids].mean(0), (len(q), 1)), atol=1e-14, rtol=0
                )
        print("Pilot passed", len(tuning), "fits", len(pred), "forecasts")
        return
    stats, deltas = summarize(data, pred)
    save(stats, directory, "allocation_metrics.csv")
    save(deltas, directory, "allocation_effects.csv")
    print(
        deltas.query("model=='combined_mlp' and reference=='training_mean'")
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    args = p.parse_args()
    with threadpool_limits(1):
        run(args.output / "pilot" if args.pilot else args.output, args.pilot)
