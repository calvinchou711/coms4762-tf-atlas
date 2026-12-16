"""Course copy of the shared numerical definitions from final_project/rebuilt_paper/analysis/allocations.py."""
# Full source SHA-256 106107f017d0cee22cc5aea271057aed93c46a9ad4225e4a4ba73ea898ddc74d
import hashlib
import numpy as np
import pandas as pd


def signature(folds):
    return tuple(sorted(tuple(np.flatnonzero(folds == k)) for k in range(5)))


def query_seed(genes, seed):
    """A fixed query gets the same tune/fit split under any fold numbering."""
    text = "\n".join([str(seed), *sorted(genes)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big")


def generate(fam, original, target=12, max_attempts=10000):
    if len(original) != len(fam) or set(original) != set(range(5)) or target < 1:
        raise ValueError("Expected five nonempty folds and at least one alternative")
    sizes = sorted(pd.Series(fam).value_counts().items(), key=lambda t: (-t[1], t[0]))
    rng = np.random.default_rng(4762)
    seen = {signature(original)}
    for _ in range(max_attempts):
        folds = np.full(len(fam), -1)
        space = np.bincount(original)
        for name, n in sizes:
            feasible = np.flatnonzero(space >= n)
            if not len(feasible):
                break
            k = rng.choice(feasible)
            folds[fam == name] = k
            space[k] -= n
        else:
            key = signature(folds)
            if key in seen:
                continue
            seen.add(key)
            if not (not space.any() and (folds >= 0).all()):
                raise ValueError("Family assignment does not fill every fold")
            yield len(seen) - 1, folds
            if len(seen) > target:
                return
    raise RuntimeError("Exhausted retry budget")
