"""Optional audit of the nine shared columns of the TF Atlas catalog.

Only the two original workbooks are needed in addition to the course copy.
Pass local files. No worksheet of screen outcomes is used in the join. Keep
the mirror's original lookup keys while using the publisher's display labels.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import RESULTS, checked, save_json
from .esmc import MANIFEST, REVISION, VECTORS
from .relatedness import SOURCE, source_data

PUBLISHER = "https://ars.els-cdn.com/content/image/1-s2.0-S0092867422014702-mmc2.xlsx"
SHA256 = "ffe5f0f4af7b6fb70a0dbc3cea3f94cedf1f0537cd2455953ad3d236bda9a7f6"
MIRROR = (
    f"https://huggingface.co/datasets/pvd232/HopTF/resolve/{REVISION}/"
    "processed/protein_embeddings/tf_atlas_morf_isoforms_esmc_600m/source/Sup_data_1.xlsx"
)
FILE = "catalog_verification.json"
KEY = "TFORF1932"
DATE = datetime(2021, 6, 1)


def read(path, digest, sheet, first):
    """Read the shared A:I fields as stored values. Do not execute formulas."""
    from openpyxl import load_workbook

    with checked(path, digest).open("rb") as handle:
        book = load_workbook(handle, read_only=True, data_only=True, keep_links=False)
        try:
            rows = book[sheet].iter_rows(min_row=first, max_col=9, values_only=True)
            header = next(rows)
            data = list(rows)
        finally:
            book.close()
    if (
        len(data) != 3550
        or header[1:3] != ("Name", "RefSeq Gene Name")
        or header[4] != "Isoform ID"
    ):
        raise ValueError("Unexpected catalog dimensions or header")
    return header, data


def compare(original, mirror):
    """Require an exact match except for the one independently identified date."""
    symbols = {}
    changed = []
    for a, b in zip(original, mirror, strict=True):
        if len(a) != 9 or len(b) != 9 or not all(isinstance(v, str) for v in a[1:3]):
            raise ValueError("Incomplete catalog entry")
        key, gene = a[1].strip(), a[2].strip()
        if not key or not gene or key in symbols:
            raise ValueError("Duplicate or incomplete product")
        symbols[key] = gene
        if a != b:
            label = (key, gene, a[4], b[4])
            if label != (KEY, "JUN", "JUN-1", DATE) or a[:4] + a[5:] != b[:4] + b[5:]:
                raise ValueError(f"Unexpected catalog mismatch for {key}")
            changed.append(key)
    if changed != [KEY]:
        raise ValueError("Expected exactly the recorded JUN label difference")
    return symbols


def audit(publisher, mirror):
    hashes = json.loads(checked(SOURCE / "MANIFEST.json", MANIFEST).read_bytes())[
        "checksums"
    ]
    mirror_sha = hashes["source/Sup_data_1.xlsx"]["sha256"]
    h, a = read(publisher, SHA256, "Table S1A", 1)
    h2, b = read(mirror, mirror_sha, "Data S1", 2)
    if h != h2:
        raise ValueError("Unequal catalog columns")
    symbols = compare(a, b)
    cells = len(a) * len(h)
    products = {k: v for k, v in symbols.items() if v not in ("GFP", "mCherry")}
    meta = source_data()
    if len(products) != 3548 or products != meta.gene_symbol.to_dict():
        raise ValueError("Different product-to-gene mapping")
    for row in b:
        key = row[1].strip()
        if key in products:
            lookup = f"{key}-{products[key]}-{str(row[4]).strip()}"
            if lookup != meta.at[key, "isoform_embedding_id"]:
                raise ValueError(f"Unexpected archived lookup key for {key}")

    # Reconstruct all gene means *without* parsing a gene or an isoform from
    # the composite key. The publisher's product ID alone identifies the row.
    def pinned(name):
        return checked(SOURCE / Path(name).name, hashes[name]["sha256"])

    vocab = json.loads(pinned("metadata/tf_atlas_morf_isoform_vocab.json").read_bytes())
    matrix = np.load(pinned(VECTORS), allow_pickle=False)
    ids = [s.split("-", 1)[0] for s in vocab]
    if (
        matrix.shape != (3548, 1152)
        or len(ids) != len(products)
        or set(ids) != set(products)
        or meta.loc[ids, "isoform_embedding_id"].tolist() != vocab
    ):
        raise ValueError("Incomplete or repeated embedding keys")
    means = (
        pd.DataFrame(matrix, index=[products[k] for k in ids]).groupby(level=0).mean()
    )
    with np.load(
        checked(
            SOURCE.parent / "extra_features.npz",
            "cbfe2da6cfe8224968322dcf02321d43240f49d991252cdf2be6fd68e81d8ebb",
        ),
        allow_pickle=False,
    ) as z:
        genes, saved = z["genes"], z["esmc"]
    if (
        len(means) != 1836
        or len(genes) != len(set(genes))
        or len(genes) != 1071
        or "JUN" not in genes
    ):
        raise ValueError("Unexpected gene set")
    np.testing.assert_array_equal(means.loc[genes].to_numpy(), saved, strict=True)
    return {
        "publisher": PUBLISHER,
        "publisher_sha256": SHA256,
        "publisher_range": "Table S1A!A1:I3551",
        "redistribution": MIRROR,
        "redistribution_sha256": mirror_sha,
        "redistribution_range": "Data S1!A2:I3552",
        "rows_including_controls": len(a),
        "fields_compared_excluding_headers": cells,
        "fields_identical": cells - 1,
        "exception": {
            "product": KEY,
            "field": "Isoform ID",
            "publisher": "JUN-1",
            "redistribution": DATE.isoformat(),
            "archived_key": meta.at[KEY, "isoform_embedding_id"],
        },
        "identical_product_gene_pairs": len(products),
        "gene_count": len(means),
        "gene_averages_checked": len(genes),
        "float32_gene_averages_identical": True,
        "join": "Stable product ID to publisher gene symbol, with equal weights for all mapped products",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("publisher", type=Path, help="Joung et al. mmc2.xlsx")
    p.add_argument("mirror", type=Path, help="HopTF Sup_data_1.xlsx")
    p.add_argument(
        "--output",
        type=Path,
        help="Save in a new directory instead of checking the record",
    )
    args = p.parse_args()
    result = audit(args.publisher, args.mirror)
    if args.output:
        save_json(result, args.output, FILE)
    elif result != json.loads((RESULTS / FILE).read_bytes()):
        raise ValueError("Catalog audit differs from the supplied result")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
