"""Reproduce cell-depth and recognition checks using only development tables.

These are repeated partitions of measured cells. They quantify sensitivity to
sampling, conditional on the original assays, predictions and atlas labels.
They cannot estimate variation across independent biological replicates.
"""

from __future__ import annotations

import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .cohort import FINAL, HERE, checked, counts, identities, save, save_json
from .geo import validate_groups
from .selection import MKL, rescue


def partition(table, draws=500):
    if (
        table.ndim != 2
        or table.dtype.kind not in "iu"
        or table.shape[1] != 9
        or len(table) < 2
        or (table < 0).any()
        or draws < 1
        or (table.sum(1) < 2).any()
    ):
        raise ValueError(
            "Need integer count vectors, two cells per gene and positive draws"
        )
    rng = np.random.default_rng(np.random.SeedSequence([476201, 2]))
    sample = np.empty((draws, *table.shape), dtype=np.int32)
    for i, (row, n) in enumerate(zip(table, table.sum(1), strict=True)):
        half = rng.multivariate_hypergeometric(row, n // 2, size=draws)
        if n % 2:
            flip = rng.random(draws) < 0.5
            half[flip] = row - half[flip]
        sample[:, i] = half
    other = table[None, :, :] - sample
    if (
        (sample < 0).any()
        or (other < 0).any()
        or np.abs(sample.sum(2) - other.sum(2)).max() > 1
    ):
        raise ValueError("Cells lost or split unevenly")
    return sample, other


def rank_correlation(a, b):
    """A constant list has no defined Spearman coefficient."""
    x, y = (rankdata(c, axis=1) for c in (a, b))
    x -= x.mean(1, keepdims=True)
    y -= y.mean(1, keepdims=True)
    den = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return np.divide((x * y).sum(1), den, out=np.full(len(x), np.nan), where=den > 0)


def primary_halves():
    genes, q, _ = identities("primary")
    _, table = counts(genes, q)
    split = partition(table)
    a, b = [half / half.sum(2, keepdims=True) for half in split]
    result = []
    for j in range(9):
        x, y = a[:, :, j], b[:, :, j]
        rho = rank_correlation(x, y)
        valid = np.isfinite(rho)
        row = dict(
            cluster=j,
            genes=len(genes),
            draws=len(x),
            valid_rho=valid.sum(),
            rho=np.median(rho[valid]) if valid.any() else np.nan,
            mean_absolute_difference_pp=np.mean(np.abs(x - y)) * 100,
        )
        if j in (6, 7):
            hits_a, hits_b = x >= 0.1, y >= 0.1
            good = hits_a.any(1) & hits_b.any(1) & ~hits_a.all(1) & ~hits_b.all(1)
            ap = np.array(
                [
                    0.5
                    * (
                        average_precision_score(hits_b[i], x[i])
                        + average_precision_score(hits_a[i], y[i])
                    )
                    for i in np.flatnonzero(good)
                ]
            )
            row.update(
                valid_ap=good.sum(),
                ap=np.median(ap),
                ap_p05=np.quantile(ap, 0.05),
                ap_p95=np.quantile(ap, 0.95),
                hits_per_half=np.median((hits_a.sum(1) + hits_b.sum(1)) / 2),
            )
        result.append(row)
    out = pd.DataFrame(result)
    old = pd.read_csv(
        checked(
            FINAL / "target_diagnostics/split_half_hit_ap.csv",
            "53c66eaf03c3f12032b5d27beb49b0a06dec8dfb8e09a356d3248496771e84dd",
        )
    )
    cols = [
        "cluster",
        "genes",
        "draws",
        "valid_ap",
        "rho",
        "ap",
        "ap_p05",
        "ap_p95",
        "hits_per_half",
    ]
    ref = [
        "cluster",
        "n_factors",
        "partitions",
        "valid_ap_partitions",
        "full_list_spearman_median",
        "hit_ap_median",
        "hit_ap_p05",
        "hit_ap_p95",
        "hits_per_half_median",
    ]
    np.testing.assert_allclose(
        out[out.cluster.isin([6, 7])][cols], old[ref], rtol=0, atol=5.1e-9
    )
    return out


def ap_draws(y, score):
    """One AP per row of binary calls for a fixed score vector, preserving ties."""
    if (
        y.ndim != 2
        or score.shape != (y.shape[1],)
        or not np.isfinite(score).all()
        or not np.isin(y, [0, 1]).all()
        or not y.any(1).all()
        or y.all(1).any()
    ):
        raise ValueError("Need complete non-degenerate draws and fixed scores")
    order = np.argsort(-score, kind="stable")
    ends = np.flatnonzero(np.r_[np.diff(score[order]) != 0, True])
    total = y[:, order].cumsum(1)[:, ends]
    return (np.diff(total, axis=1, prepend=0) * total / (ends + 1)).sum(1) / total[
        :, -1
    ]


def equal_depth():
    genes, q, _ = identities("rescue")
    pooled, primary = counts(genes, q)
    res = pooled - primary
    keep = res.sum(1) >= 100
    n = res[keep].sum(1)
    k = res[keep, 6]
    frame = rescue()[0].loc[genes[keep]]
    if len(n) != 72:
        raise ValueError("Different fixed-depth comparison roster")
    out = []
    for depth in [None, 100, 50, 20]:
        sampled = (
            k[None, :]
            if not depth
            else np.random.default_rng(483).hypergeometric(
                k, n - k, depth, size=(2000, len(k))
            )
        )
        totals = n if not depth else depth
        if (sampled > k).any() or (totals - sampled > n - k).any():
            raise ValueError("Invalid finite subsample")
        effect = (sampled + 0.5) / (totals - sampled + 0.5) * (1859.5 / 141.5) >= 2
        if not depth:
            np.testing.assert_array_equal(effect[0], frame.c6_log2_odds >= 1)
        ap = {
            name: ap_draws(effect, frame[method].to_numpy())
            for name, method in (
                ("family", "family_ridge_b0"),
                ("KRR", "krr_3mod_b0"),
                ("MKL", MKL),
            )
        }
        delta = ap["MKL"] - ap["family"]
        out.append(
            dict(
                depth=depth or "observed",
                genes=len(k),
                draws=len(effect),
                above=np.median(effect.sum(1)),
                **{key: np.median(v) for key, v in ap.items()},
                gain=np.median(delta),
                low=np.quantile(delta, 0.025) if depth else None,
                high=np.quantile(delta, 0.975) if depth else None,
            )
        )
    return pd.DataFrame(out)


def unique_first(a):
    hit = np.isclose(a, a.max(axis=-1, keepdims=True), rtol=0, atol=1e-12)
    return hit.diagonal(axis1=-2, axis2=-1) & (hit.sum(-1) == 1)


def recognition():
    cells = pd.read_csv(
        checked(
            HERE / "inputs/approved_markers.csv.gz",
            "7520d9d886a40615319937351004542ccd43a93df693df5b36ac13da19544155",
        ),
        dtype={"batch": str, "louvain": str, "difflouvain": str},
        keep_default_na=False,
    )
    validate_groups(cells)
    data = cells[~cells.gene.isin(["GFP", "mCherry"])]
    table = (
        data[data.louvain == "6"]
        .pivot(index=["batch", "gene"], columns="difflouvain", values="cells")
        .fillna(0)
        .astype(int)
    )
    totals = data.groupby(["batch", "gene"]).cells.sum()
    shared = totals.loc["0"].index.intersection(totals.loc["1"].index).sort_values()
    primary, rescue_counts = table.loc["0"], table.loc["1"]
    both = primary.index.intersection(rescue_counts.index).sort_values()
    hit_fraction = primary.sum(1) / totals.loc["0"]
    strong = shared.intersection(hit_fraction[hit_fraction >= 0.10].index).sort_values()
    if (len(shared), len(both), len(strong), len(rescue_counts)) != (
        75,
        64,
        12,
        157,
    ) or not strong.isin(both).all():
        raise ValueError("Profile coverage mismatch")

    def root(t):
        return np.sqrt(t.div(t.sum(1), axis=0).to_numpy())

    out = {"shared": len(shared), "both_defined": len(both)}
    for name, pool in [
        ("strong", strong),
        ("others", both.difference(strong)),
        ("all", both),
    ]:
        matrix = root(primary.loc[pool]) @ root(rescue_counts.loc[pool]).T
        match = matrix.diagonal().mean()
        idx = np.arange(len(pool))
        rng = np.random.default_rng(483)
        shuffled = np.array(
            [matrix[idx, rng.permutation(idx)].mean() for _ in range(10000)]
        )
        out[name] = dict(
            genes=len(pool),
            same=match,
            shuffled=shuffled.mean(),
            unique_first=int(unique_first(matrix).sum()),
            shuffles_ge=int((shuffled >= match).sum()),
        )
    a, b = primary.loc[strong], rescue_counts.loc[strong]
    s = root(a) @ root(b).T
    old = pd.read_csv(
        checked(
            FINAL / "review/profile_affinity.csv",
            "9d8eca8e8af41a2143235135b77e3b23d4f0ac198300117fbe9934cf83139985",
        ),
        index_col=0,
    )
    np.testing.assert_allclose(old.loc[strong, strong], s, atol=1e-14, rtol=0)
    old_ranks = pd.read_csv(
        checked(
            FINAL / "review/profile_matches.csv",
            "31e454aec76a0f65001445c1438f0cab692a3689b15dcac07de866826c34c393",
        ),
        index_col=0,
    )
    for pool in (strong, rescue_counts.index.intersection(shared), rescue_counts.index):
        score = root(a) @ root(rescue_counts.loc[pool]).T
        rank = rankdata(-score, axis=1)[
            np.arange(len(strong)), pool.get_indexer(strong)
        ]
        np.testing.assert_array_equal(
            old_ranks.loc[strong, f"Rank of {len(pool)}"], rank
        )
        out[f"first_of_{len(pool)}"] = int((rank == 1).sum())
    depth = min(a.sum(1).min(), b.sum(1).min())
    rng = np.random.default_rng(483)

    def sample(t):
        return np.sqrt(
            np.stack(
                [
                    rng.multivariate_hypergeometric(row, depth, size=1000)
                    for row in t.to_numpy()
                ],
                axis=1,
            )
            / depth
        )

    subsampled = sample(a) @ sample(b).transpose(0, 2, 1)
    out["subsample"] = dict(
        cells=int(depth), mean_unique_first=unique_first(subsampled).sum(1).mean()
    )
    manifest = identities("primary")[2]
    labels = np.array([";".join(manifest["dbd_families"][g]) for g in strong])
    groups = [
        np.flatnonzero(labels == f)
        for f in pd.unique(labels)
        if (labels == f).sum() > 1
    ]
    if sorted(map(len, groups)) != [2, 6]:
        raise ValueError("Changed positive-family groups")
    rows = np.concatenate(groups)
    orders = np.stack(
        [np.concatenate(order) for order in product(*map(permutations, groups))]
    )
    null = s[rows, orders].mean(1)
    observed = s[rows, rows].mean()
    out["within_family"] = dict(
        assignments=len(null),
        same=observed,
        reassigned=null.mean(),
        assignments_ge=int((null >= observed).sum()),
    )
    return out


def run(directory):
    half = primary_halves()
    sample = equal_depth()
    profiles = recognition()
    save(half, directory, "primary_repeatability.csv")
    save(sample, directory, "rescue_depth.csv")
    save_json(profiles, directory, "recognition.json")
    print(half.round(5).to_string(index=False))
    print(sample.round(5).to_string(index=False))
    print(profiles)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    with threadpool_limits(1):
        run(p.parse_args().output)
