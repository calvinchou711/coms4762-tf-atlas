"""Course copy of the shared numerical definitions from final_project/rebuilt_paper/analysis/matched_refit.py."""
# Full source SHA-256 dba117008f01b524b96cb3625f47040e5fcabfd4d72893bfd3af205ee2ca17d3
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


HERE = Path(__file__).resolve().parent


INPUT = HERE / "inputs"


@dataclass(frozen=True)
class Data:
    d: pd.DataFrame
    genes: pd.Index
    y: np.ndarray
    hits: np.ndarray
    lab: np.ndarray
    fam: np.ndarray
    cov: np.ndarray
    X: list


def standardize(values, train):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all() or not len(train):
        raise ValueError("Invalid covariates")
    centered = values - values[train].mean(0)
    return centered / np.maximum(values[train].std(0), 1e-8)


def match(x, lab, rel, others):
    """Match by joint label. Return None only for provable stratum shortage."""
    if not len(rel) or not np.isfinite(x).all() or not np.isin(lab, [0, 1, 2, 3]).all():
        raise ValueError("Invalid matching data")
    if (np.bincount(lab[rel], minlength=4) > np.bincount(lab[others], minlength=4)).any():
        return None
    dist = cdist(x[rel], x[others], metric="sqeuclidean")
    if not np.isfinite(dist).all():
        raise ValueError("Nonfinite distance")
    dist[lab[rel, None] != lab[others]] = np.inf
    i, j = linear_sum_assignment(dist)
    if len(i) != len(rel) or not np.array_equal(lab[rel], lab[others[j]]):
        raise ValueError("Incomplete assignment or incompatible labels")
    return others[j], dist[i, j]


def validate_split(train, q, size):
    if (
        not len(train)
        or not len(q)
        or len(set(train) | set(q)) != len(train) + len(q)
        or not set(train).union(q).issubset(range(size))
    ):
        raise ValueError("Invalid training or query indices")


def predict(train, q, fields, targets):
    validate_split(train, q, len(targets))
    if not fields or not np.isfinite(targets[train]).all():
        raise ValueError("Need finite training responses and input views")
    im = np.r_[train, q]
    s = 0
    for field in fields:
        if len(field) != len(targets):
            raise ValueError("Inconsistent input length")
        a = standardize(field, train)[im]
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
        s += a @ a[: len(train)].T / len(fields)
    mean = targets[train].mean(0)
    for degree, K in [(1, s), (2, ((1 + s) / 2) ** 2)]:
        m = K[: len(train)].mean(0)
        kc = K - m - K.mean(1)[:, None] + m.mean()
        for penalty in [0.05, 0.1, 0.2, 0.5]:
            sol = solve(
                kc[: len(train)] + penalty * np.eye(len(train)),
                targets[train] - mean,
                assume_a="pos",
            )
            yield degree, penalty, mean + kc[len(train) :] @ sol
