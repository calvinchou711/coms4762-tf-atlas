"""Course copy of the shared numerical definitions from final_project/rebuilt_paper/analysis/score_exchange.py."""
# Full source SHA-256 7bd80904064aecc83994fe824fa75c7f191f88a26c54a39834697792919d8bec
import numpy as np


def hierarchical(frame, cols=("retain", "omit")):
    """Count repeated pairs once. Then average within each hit and within each family."""
    if frame.empty or not np.isfinite(frame[list(cols)].to_numpy()).all():
        raise ValueError("Need finite pair scores")
    pair = frame.groupby(["family", "gene_H", "gene_N"])[list(cols)].mean()
    byhit = pair.groupby(level=[0, 1]).mean()
    return pair, byhit, byhit.groupby(level=0).mean()
