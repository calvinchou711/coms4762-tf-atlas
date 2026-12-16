"""Course copy of the shared numerical definitions from final_project/gcp_nextgen/dev_benchmarks.py."""
# Full source SHA-256 b4a3415da93446f1aa92753cb186ffdf5d6c586bdc2230b57876d1ce7351556c
import numpy as np


def resamples(truth, *, draws=2000, seed=483, mode="primary", include_degenerate=False):
    # Match the random-number generators and the sorted gene order in each archive.
    n, _ = truth.shape
    rng = np.random.default_rng(seed)
    if mode == "primary":
        w = rng.multinomial(n, np.full(n, 1/n), size=draws)
    elif mode == "rescue":
        ix = rng.integers(n, size=(draws,n))
        w = np.zeros((draws,n), dtype=np.int32)
        np.add.at(w, (np.arange(draws)[:,None], ix), 1)
    else:
        raise ValueError("Unrecognized resampling mode")
    if include_degenerate:
        return w
    totals = w @ truth
    valid = (totals > 0).all(axis=1)
    if mode == "rescue":
        valid &= (totals < n).all(axis=1)
    return w[valid]


def topk_hits(y, score, k=20):
    cutoff = np.sort(score)[-min(k,len(y))]
    selected, tied = score > cutoff, score == cutoff
    return float(y[selected].sum() + (min(k,len(y)) - selected.sum()) * y[tied].mean())
