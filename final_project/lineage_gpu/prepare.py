"""Build an input bundle with no rescue outcomes or test genes."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .features import load_features
else:
    from features import load_features

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "final_project/gcp_nextgen"


def prepare(path):
    if not __debug__:
        raise RuntimeError("Run without -O for all scientific checks")
    with gzip.open(BASE / "identity_manifest.json.gz", "rt") as stream:
        registry = json.load(stream)
    primary, rescue = [set(registry["development"][s]) for s in ("primary", "rescue")]
    genes = sorted(primary | rescue)
    assert (len(primary), len(rescue), len(genes)) == (821, 163, 909)
    manifest = BASE / "regime_folds.json.gz"
    with gzip.open(manifest, "rb") as stream:
        raw = stream.read()
    audit = json.loads((BASE / "regime_audit.json").read_text())
    assert (
        hashlib.sha256(raw).hexdigest() == audit["fold_manifest"]["uncompressed_sha256"]
    )
    assert audit["identity_gate_passed"]
    blocks = json.loads(raw)["protocols"]["a_rescue"]
    assert len(blocks) == 5
    assert sorted(g for b in blocks for g in b["query"]) == sorted(rescue)
    indices = {gene: i for i, gene in enumerate(genes)}

    def pack(block, parent):
        fit, query = block["fit_primary"], block["query"]
        assert set(fit) == parent - set(query)
        assert not set(fit).intersection(query)
        return {
            "train": [indices[g] for g in fit],
            "query": [indices[g] for g in query],
        }

    splits = []
    for outer in blocks:
        fold = pack(outer, primary)
        retained = set(outer["fit_primary"])
        assert sorted(g for b in outer["inner"] for g in b["query"]) == sorted(retained)
        fold.update(
            fold=int(outer["fold"]), inner=[pack(b, retained) for b in outer["inner"]]
        )
        splits.append(fold)
    # Filter on disk. The worker receives only primary-screen counts in cluster 6.
    data = pd.read_parquet(
        BASE / "stage1/artifacts/state_groups.parquet",
        filters=[("batch", "=", "0"), ("louvain", "=", "6")],
    )
    table = data.pivot_table(
        index="gene", columns="difflouvain", values="cells", aggfunc="sum", fill_value=0
    )
    assert (
        set(table.index) <= primary
        and table.shape == (740, 25)
        and table.values.sum() == 8067
    )
    counts = table.reindex(genes, fill_value=0).to_numpy(np.int32)
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path,
        genes=np.array(genes),
        states=np.array(table.columns.tolist()),
        splits=np.array(json.dumps(splits)),
        counts=counts,
        **load_features(ROOT, genes),
    )
    print("Prepared", path, "SHA-256", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    prepare(parser.parse_args().path)
