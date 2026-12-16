"""Validate the approved GEO subset and reproduce the broad-state marker figure.

The full audit compares two independent extractions byte for byte at the array
level, including every nonzero count. The portable path needs only the compact
count table for the previously approved 821 primary TFs and 163 rescue TFs,
plus two controls. No held-out TF contributes to this figure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohort import CLUSTERS, GCP, HERE, ROOT, checked, counts, identities, save, save_json

ART = GCP / "stage1/artifacts"
GEO = "GSE217460_210322_TFAtlas_"
RAW = {
    "subsample_raw": "7ba02169400c77214fb74ac3763ecb744b28a3dad12fb98c50db487726ad0aa9",
    "differentiated_raw": "f5c8d3b416cde0f9fb23619db36fb9fc979b302527204ed0ee0526ceeb894955",
    "raw": "f106766160c81ad16b9a4402f9e4d204b894a591dfecaacd4a44ba5e8dd683b1",
}
COLUMNS = ["batch", "gene", "louvain", "difflouvain"]
MARKERS = ["POU5F1", "NANOG", "FBN2", "TAGLN", "KRT8", "KRT18", "ZIC1", "SLC1A3"]
CONTROLS = {"GFP", "mCherry"}


def validate_groups(groups):
    if (groups.duplicated(COLUMNS).any() or set(groups.batch) != {"0", "1"}
            or set(groups.louvain) != set(CLUSTERS)
            or (groups.cells < 1).any() or groups.cells.sum() != 538214
            or not groups.louvain.isin(["6", "7", "8"]).equals(groups.difflouvain.ne(""))
            or groups.difflouvain.nunique() != 26):
        raise ValueError("Invalid or incomplete GEO state table")
    cells = {}
    for batch, name in [("0", "primary"), ("1", "rescue")]:
        a = groups[groups.batch == batch].groupby(["gene", "louvain"]).cells.sum().unstack(fill_value=0)
        genes, quarantine, _ = identities(name)
        if batch == "1":
            ctrl = pd.read_csv(ROOT / "data/processed/control_cluster_counts.csv", index_col=0)
            if set(ctrl.index) != CONTROLS:
                raise ValueError("Control names differ")
            np.testing.assert_array_equal(a.loc[ctrl.index, CLUSTERS], ctrl[CLUSTERS])
            a = a.drop(ctrl.index)
            cells["control"] = int(ctrl.values.sum())
        np.testing.assert_array_equal(a.index, genes)
        pooled, primary = counts(genes, quarantine)
        np.testing.assert_array_equal(a[CLUSTERS], primary if batch == "0" else pooled - primary)
        cells[name] = int(a.values.sum())
    return cells


def marker_summary(groups):
    """Pooled raw counts per million. The denominator includes every transcript."""
    cells = validate_groups(groups)
    if ((groups[MARKERS] < 0).any().any()
            or (groups[MARKERS].sum(axis=1) > groups.library).any() or (groups.library < 1).any()):
        raise ValueError("Invalid marker count or library size")
    p = groups[groups.batch == "0"].copy()
    p["cluster"] = np.where(p.louvain.astype(int) < 6, "0-5", p.louvain)
    raw = p.groupby("cluster")[["cells", "library", *MARKERS]].sum()
    out = raw.copy()
    out[MARKERS] = raw[MARKERS].div(raw.library, axis=0) * 1e6
    return out.reset_index(), cells


def compare_arrays(src, old, obs, groups):
    import h5py
    import scipy.sparse as sp
    group_codes = pd.MultiIndex.from_frame(groups[COLUMNS]).get_indexer(pd.MultiIndex.from_frame(obs[COLUMNS]))
    np.testing.assert_array_equal(np.bincount(group_codes), groups.cells)
    totals = np.zeros((len(groups), 1 + len(MARKERS)), dtype=np.int64)
    with h5py.File(src / "approved_counts.h5") as a, h5py.File(old / "approved_counts.h5") as b:
        cell_digest = hashlib.sha256(("\n".join(obs.index) + "\n").encode()).hexdigest()
        if set(a) != set(b) or (a.attrs["cell_id_sha256"], b.attrs["cell_id_sha256"]) != (cell_digest,) * 2:
            raise ValueError("Approved cell IDs disagree")
        if "shape" not in a.attrs or "shape" not in b.attrs:
            raise ValueError("Sparse matrix shape missing")
        np.testing.assert_array_equal(a.attrs["shape"], b.attrs["shape"])
        gene = a["genes"].asstr()[:]
        np.testing.assert_array_equal(b["genes"].asstr()[:], gene)
        np.testing.assert_array_equal(a.attrs["shape"], [len(obs), len(gene)])
        columns = pd.Index(gene).get_indexer(MARKERS)
        if min(columns) < 0:
            raise ValueError("Marker missing")
        ptr = a["indptr"][:]
        np.testing.assert_array_equal(ptr, b["indptr"][:])
        nnz = int(ptr[-1])
        if any(len(h[k]) != nnz for h in (a, b) for k in ["data", "indices"]):
            raise ValueError("Truncated sparse matrix")
        # Read each contiguous block once. Validate the group accumulator against
        # the separately stored HDF5 table as well as the original cell matrix.
        for start in range(0, len(obs), 4096):
            stop = min(start + 4096, len(obs))
            sl = slice(ptr[start], ptr[stop])
            v, ix = a["data"][sl], a["indices"][sl]
            np.testing.assert_array_equal(v, b["data"][sl], strict=True)
            np.testing.assert_array_equal(ix, b["indices"][sl], strict=True)
            if not np.all(v > 0) or ix.max() >= len(gene):
                raise ValueError("Invalid sparse values")
            mat = sp.csr_matrix((v, ix.astype("i4"), ptr[start:stop+1] - ptr[start]),
                                shape=(stop-start, len(gene)))
            markers = np.column_stack([np.asarray(mat.sum(axis=1, dtype="i8")).ravel(),
                                       mat[:, columns].toarray()])
            np.add.at(totals, group_codes[start:stop], markers)
    with h5py.File(old / "state_counts.h5") as f:
        group_digest = hashlib.sha256(groups.to_csv(index=False).encode()).hexdigest()
        if group_digest != f.attrs["groups_sha256"]:
            raise ValueError("Approved state group labels changed")
        np.testing.assert_array_equal(f["genes"].asstr()[:], gene)
        for i in range(0, len(groups), 256):
            v = f["counts"][i:i+256]
            np.testing.assert_array_equal(totals[i:i+256, 0], v.sum(1, dtype="i8"))
            np.testing.assert_array_equal(totals[i:i+256, 1:], v[:, columns])
    audit = dict(nonzeros=nnz, cell_sha256=cell_digest, groups_sha256=group_digest,
                 transcripts=len(gene), identical_sparse_arrays=True, identical_group_markers=True)
    return totals, audit


def extracted(src, out, cap):
    for suffix, sha in RAW.items():
        name = GEO + suffix + ".h5ad.gz"
        checked((cap or GCP / "cache/public" / name) if suffix.startswith("subsample")
                else ROOT / "data/raw" / name, sha)
    if src.resolve() == ART.resolve():
        raise ValueError("Supply an independent, freshly extracted directory")
    obs = pd.read_parquet(src / "approved_cell_metadata.parquet")
    pd.testing.assert_frame_equal(obs, pd.read_parquet(ART / "approved_cell_metadata.parquet"), check_exact=True)
    audit = json.loads((src / "input_audit.json").read_bytes())
    if audit != json.loads((ART / "input_audit.json").read_bytes()):
        raise ValueError("Extraction receipts diverged")
    groups = pd.read_parquet(ART / "state_groups.parquet")
    cells = validate_groups(groups)
    totals, record = compare_arrays(src, ART, obs, groups)
    groups[["library", *MARKERS]] = totals
    save(groups, out, "approved_markers.csv.gz")
    save_json(dict(sources=RAW, cells=cells, identical_cell_metadata=True, **record), out, "geo_audit.json")
    return groups


def main(out, src=None, cap=None):
    if src:
        groups = extracted(src, out, cap)
    else:
        path = checked(HERE / "inputs/approved_markers.csv.gz", "7520d9d886a40615319937351004542ccd43a93df693df5b36ac13da19544155")
        groups = pd.read_csv(path, keep_default_na=False, dtype=dict.fromkeys(COLUMNS, str))
    markers, cells = marker_summary(groups)
    save(markers, out, "marker_cpm.csv")
    print(cells)
    print(markers.round(3).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    p.add_argument("--extracted", type=Path, help="Fresh allowlisted output of stage1.extract")
    p.add_argument("--cap", type=Path, help="Optional path to the pinned GEO subsample")
    a = p.parse_args()
    main(a.output, a.extracted, a.cap)
