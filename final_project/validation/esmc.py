"""Check the published HopTF ESM-C vectors and reproduce each gene average.

The per-product encoder output is a fixed source. This check redoes the
aggregation without observing cell frequencies, screen results or test labels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import checked, context, load, save_json
from .relatedness import SOURCE, source_data

MANIFEST = "5d8cd8e811e2c506b3482f21a390c8c159332ebfaed4035cc7637329bdf22570"
REVISION = "32850ce0426d4331ce5ce97df9a01503c2777aa2"
VECTORS = "tf_atlas_morf_isoforms_esmc_600m_mean_non_special.npy"


def audit():
    hashes = json.loads(checked(SOURCE / "MANIFEST.json", MANIFEST).read_bytes())[
        "checksums"
    ]

    def pinned(key):
        return checked(SOURCE / Path(key).name, hashes[key]["sha256"])

    names = json.loads(pinned("metadata/tf_atlas_morf_isoform_vocab.json").read_bytes())
    x = np.load(pinned(VECTORS), allow_pickle=False)
    meta = source_data().set_index("isoform_embedding_id", verify_integrity=True)
    if (
        x.shape != (3548, 1152)
        or x.dtype != np.float32
        or not np.isfinite(x).all()
        or len(set(names)) != len(names)
        or len(names) != len(x)
        or set(names) != set(meta.index)
    ):
        raise ValueError("Unexpected source products or embeddings")
    symbols = meta.loc[names, "gene_symbol"]
    if symbols.isna().any() or symbols.nunique() != 1836:
        raise ValueError("Unexpected product-to-gene mapping")
    with np.load(
        checked(
            SOURCE.parent / "extra_features.npz",
            "cbfe2da6cfe8224968322dcf02321d43240f49d991252cdf2be6fd68e81d8ebb",
        ),
        allow_pickle=False,
    ) as z:
        genes, observed = z["genes"], z["esmc"]
    if sorted(genes) != context()["common"]:
        raise ValueError("Common gene IDs changed")
    groups = pd.DataFrame(x, index=symbols.to_numpy()).groupby(level=0)
    avg = groups.mean().loc[genes].to_numpy()
    np.testing.assert_array_equal(avg, observed)
    # Independent double-precision reduction, one equally weighted row per product.
    idx = pd.Index(genes).get_indexer(symbols)
    counts = np.bincount(idx[idx >= 0], minlength=len(genes))
    sums = np.zeros((len(genes), x.shape[1]), dtype=float)
    np.add.at(sums, idx[idx >= 0], x[idx >= 0])
    if counts.min() < 1 or counts.sum() != 2448:
        raise ValueError("Unexpected common product coverage")
    exact = sums / counts[:, None]
    np.testing.assert_allclose(exact, observed, rtol=0, atol=1e-7)
    data = load()
    selected = pd.Index(genes).get_indexer(data.genes)
    if (selected < 0).any():
        raise ValueError("Missing matched development genes")
    np.testing.assert_array_equal(data.features["esmc"], observed[selected])
    return dict(
        source_revision=REVISION,
        source_vectors_sha256=hashes[VECTORS]["sha256"],
        source_products=len(x),
        library_genes=symbols.nunique(),
        dimension=x.shape[1],
        common_products=int(counts.sum()),
        common_genes=len(genes),
        matched_genes=len(selected),
        all_float32_means_equal=True,
        max_absolute_difference_float64=float(np.max(np.abs(exact - observed))),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    dest = p.parse_args().output
    result = audit()
    save_json(result, dest, "esmc_verification.json")
    print(json.dumps(result, indent=2))
