"""Course copy of the shared numerical definitions from final_project/rebuilt_paper/analysis/replay.py."""
# Full source SHA-256 c38e176db853600a425546274f8135e0b134144045feef16f4bf12801fbd54e5
import numpy as np
import pandas as pd
from scipy.linalg import eigh, solve
from sklearn.metrics import average_precision_score as AP
from sklearn.model_selection import KFold, StratifiedKFold
from threadpoolctl import threadpool_limits
from .matched_refit import INPUT, predict, standardize, validate_split


def linear(fit, q, fields, targets):
    validate_split(fit, q, len(targets))
    if len(fit) < 2 or not fields or not np.isfinite(targets[fit]).all():
        raise ValueError("Need two or more finite training rows")
    blocks = []
    for x in fields[:2]:
        z = standardize(x, fit)
        k = min(64, len(fit) - 1, z.shape[1])
        if not k:
            raise ValueError("Empty input view")
        v, b = eigh(z[fit] @ z[fit].T, subset_by_index=[len(fit) - k, len(fit) - 1])
        supported = v > max(1e-10, np.finfo(float).eps * max(z[fit].shape) * v[-1])
        if not supported.any():
            continue
        v, b = v[supported], b[:, supported]
        projected = z @ z[fit].T @ (b / np.sqrt(v))
        blocks.append(projected / np.sqrt(v.mean() / len(fit)))
    mu = targets[fit].mean(0)
    if not blocks:
        return np.tile(mu, (len(q), 1))
    z = np.column_stack(blocks)
    z -= z[fit].mean(0)
    coef = solve(
        z[fit].T @ z[fit] + 200 * np.eye(z.shape[1]),
        z[fit].T @ (targets[fit] - mu),
        assume_a="pos",
    )
    return mu + z[q] @ coef


def plans(genes, fam):
    original = pd.read_csv(INPUT / "gene_splits.csv").gene
    order = genes.get_indexer(original[original.isin(genes)])
    if not (sorted(order) == list(range(len(genes)))):
        raise ValueError("Expected original order to be a permutation")
    fold = np.zeros(len(genes), dtype=int)
    ns = np.zeros(5, dtype=int)
    for label, m in sorted(
        pd.Series(fam).value_counts().items(), key=lambda pair: (-pair[1], pair[0])
    ):
        f = ns.argmin()
        fold[fam == label] = f
        ns[f] += m
    yield "family_disjoint", 0, 742, order, fold
    for r, seed in enumerate([742, 1742, 2742]):
        fold = np.empty(len(genes), dtype=int)
        fold[np.random.default_rng(seed).permutation(order)] = np.repeat(np.arange(5), ns)
        yield "matched_random", r, seed, order, fold


def choose(tr, fields, seed, targets):
    """Pool inner scores. Use shuffled KFold only if stratification is infeasible."""
    if len(tr) < 3 or targets.shape[1] != 2:
        raise ValueError("Need at least three genes and two endpoints")
    truth = []
    scores = []
    hits = (targets[tr] >= 0.1).astype(int)
    strata = np.where(hits[:, 1], 2, hits[:, 0])
    sparse = np.unique(strata, return_counts=True)[1].min() < 3
    splitter = (KFold if sparse else StratifiedKFold)(3, shuffle=True, random_state=seed)
    for a, b in splitter.split(tr, strata):
        truth.append(hits[b])
        scores.append(np.stack([p for _, _, p in predict(tr[a], tr[b], fields, targets)]))
    h = np.vstack(truth)
    usable = np.flatnonzero((h.sum(0) > 0) & (h.sum(0) < len(h)))
    if not len(usable):
        raise ValueError("No informative endpoint for inner selection")
    return np.array(
        [np.mean([AP(h[:, j], v[:, j]) for j in usable]) for v in np.concatenate(scores, axis=1)]
    )


def reconstruct(data, ref, grid):
    """Check kernels against supplied development data, without writing any output."""
    genes, X = data.genes, data.X
    records = []
    with threadpool_limits(limits=2):
        for tag, r, seed, order, fold in plans(genes, data.fam):
            part = ref[(ref.protocol == tag) & (ref["repeat"] == r)]
            for k in range(5):
                train = order[fold[order] != k]
                q = order[fold[order] == k]
                for model, source in [
                    ("krr_3mod", X),
                    ("krr_2mod", X[:2]),
                    ("combined_ridge", None),
                ]:
                    rhs = part[part.model == model].set_index("gene").loc[genes[q]]
                    if not (rhs.fold.eq(k).all()):
                        raise ValueError("Incorrect query fold")
                    gap = 0.0
                    if source is None:
                        prediction = linear(train, q, X, data.y)
                    else:
                        check = grid[
                            (grid.stage == tag)
                            & (grid["repeat"] == r)
                            & (grid.fold == k)
                            & (grid.model == model)
                        ].sort_values(["degree", "alpha"])
                        score = choose(train, source, seed + 100 + k, data.y)
                        if len(check) != 8 or check.selected.sum() != 1 or not np.isfinite(score).all():
                            raise ValueError("Incomplete inner kernel search")
                        gap = np.max(abs(score - check.inner_macro_ap.values))
                        if not (gap < 1e-9 and check.iloc[score.argmax()].selected):
                            raise ValueError(
                                "Inner scores or selected option changed",
                                (
                                    tag,
                                    r,
                                    k,
                                    model,
                                    gap,
                                ),
                            )
                        prediction = list(predict(train, q, source, data.y))[score.argmax()][2]
                    delta = np.abs(rhs[["pred6", "pred7"]].values - prediction).max()
                    if not (delta < 1e-8):
                        raise ValueError(
                            "Predictions differ from the stored values", (model, delta)
                        )
                    records.append([tag, r, k, model, gap, delta])
            print("Reproduced", tag, r, flush=True)
    table = pd.DataFrame(
        records,
        columns=[
            "scheme",
            "repeat",
            "fold",
            "model",
            "max_inner_AP_error",
            "max_prediction_error",
        ],
    )
    if len(table) != 60 or table.duplicated(["scheme", "repeat", "fold", "model"]).any():
        raise ValueError("Missing or duplicate refit")
    return table
