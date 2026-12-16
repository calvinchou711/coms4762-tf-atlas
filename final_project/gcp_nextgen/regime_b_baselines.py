"""Course copy of the shared numerical definitions from final_project/gcp_nextgen/regime_b_baselines.py."""
# Full source SHA-256 655ebd3368520edfd14364dfd6db1b6f4582a9bbe69318573dd7d54a224f5608
import numpy as np
from scipy.linalg import cho_factor, cho_solve


GRID = [(degree, alpha) for degree in (1, 2) for alpha in (.05, .1, .2, .5)]


def krr_grid(x, y, fit, query):
    fit, query = np.asarray(fit), np.asarray(query)
    if (fit.ndim != 1 or query.ndim != 1 or fit.dtype.kind not in "iu" or query.dtype.kind not in "iu"
            or not len(fit) or not len(query) or len(set(fit) | set(query)) != len(fit) + len(query)
            or min(fit.min(), query.min()) < 0 or max(fit.max(), query.max()) >= len(y)
            or not len(x) or any(a.ndim != 2 or len(a) != len(y) or not a.shape[1] for a in x)):
        raise ValueError("Invalid training scope or target")
    target = y[fit]
    if not np.isfinite(target).all():
        raise ValueError("Invalid training scope or target")
    mean_y = target.mean(axis=0)
    centered_y = target - mean_y
    sim = np.zeros((len(fit), len(fit)))
    cross = np.zeros((len(query), len(fit)))
    for values in x:
        if not np.isfinite(values[np.r_[fit, query]]).all():
            raise ValueError("Nonfinite fold features")
        train = values[fit].astype(np.float64, copy=True)
        mu = train.mean(axis=0)
        sd = np.maximum(train.std(axis=0), 1e-8)
        train -= mu
        train /= sd
        held = (values[query] - mu) / sd
        train /= np.maximum(np.linalg.norm(train, axis=1, keepdims=True), 1e-12)
        held /= np.maximum(np.linalg.norm(held, axis=1, keepdims=True), 1e-12)
        sim += train @ train.T
        cross += held @ train.T
    sim /= len(x)
    cross /= len(x)
    pred = []
    for degree in (1, 2):
        k = sim if degree == 1 else ((1 + sim) / 2) ** 2
        q = cross if degree == 1 else ((1 + cross) / 2) ** 2
        columns = k.mean(axis=0)
        kc = k - k.mean(axis=1, keepdims=True) - columns + columns.mean()
        qc = q - q.mean(axis=1, keepdims=True) - columns + columns.mean()
        for _, alpha in (pair for pair in GRID if pair[0] == degree):
            regularized = kc.copy()
            regularized.flat[::len(fit) + 1] += alpha
            coef = cho_solve(cho_factor(regularized, check_finite=False), centered_y, check_finite=False)
            pred.append(mean_y + qc @ coef)
    scores = np.stack(pred)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite fold predictions")
    return scores
