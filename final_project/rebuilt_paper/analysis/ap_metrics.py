"""Non-interpolated AP with ties, reusable for clustered bootstrap samples."""

import numpy as np


def weights(blocks, seed=483, integer=False, draws=2000):
    names, ind = np.unique(blocks, return_inverse=True)
    count = len(names)
    if not count or np.ndim(blocks) != 1 or draws < 1:
        raise ValueError("Need blocks and a positive number of draws")
    rng = np.random.default_rng(seed)
    if integer:
        ix = rng.integers(count, size=(draws, count))
        v = np.zeros((draws, count), dtype=int)
        np.add.at(v, (np.arange(draws)[:, None], ix), 1)
    else:
        v = rng.multinomial(count, np.ones(count) / count, size=draws)
    return v[:, ind]


def weighted_ap(y, s, w):
    """Tie groups enter together. Return NaN for a draw with no positive mass."""
    y, s, w = np.asarray(y), np.asarray(s, float), np.asarray(w)
    if (
        y.ndim != 1
        or not y.size
        or y.shape != s.shape
        or w.ndim != 2
        or w.shape[1] != len(y)
        or not np.isin(y, [0, 1]).all()
        or not np.isfinite(s).all()
        or not np.isfinite(w).all()
        or (w < 0).any()
    ):
        raise ValueError("Expected aligned binary hits, finite scores and nonnegative weights")
    a = np.argsort(-s, kind="stable")
    ends = np.r_[np.flatnonzero(s[a][1:] != s[a][:-1]), len(a) - 1]
    tp = np.cumsum(w[:, a] * y[a], axis=1, dtype=float)[:, ends]
    n = np.cumsum(w[:, a], axis=1, dtype=float)[:, ends]
    prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
    gain = (prec * np.diff(tp, axis=1, prepend=0)).sum(axis=1)
    return np.divide(gain, tp[:, -1], out=np.full(len(w), np.nan), where=tp[:, -1] > 0)


def ci(x):
    """Require callers to define a common valid draw mask before pairing."""
    x = np.asarray(x)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite vector of paired draws")
    return np.quantile(x, [0.025, 0.975])


def random_ap(n, m):
    """Expected AP for uniform random ordering of n distinct scores with m hits."""
    if n < 1 or not 0 < m <= n or int(n) != n or int(m) != m:
        raise ValueError("Expected 1 <= hits <= total")
    if n == 1:
        return 1.0
    return np.mean([(1 + (r - 1) * (m - 1) / (n - 1)) / r for r in range(1, n + 1)])
