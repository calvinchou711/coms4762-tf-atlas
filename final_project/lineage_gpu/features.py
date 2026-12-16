"""Raw development-only features used by gcp_nextgen/stage4/views.py.

The native cache already contains construct-averaged ESMC-6B and ESM3
representations. GenePT comes from the same source as stage4/fold_inputs.py.
Any centering, scaling or dimensionality reduction belongs in each training fold.
"""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


_NATIVE_ID = "aab0861149dac126a7f5dc974ac7407d00f0a94a8d0a8e60eee2dd3c66f667ce"
_NATIVE_SHA = "ac3615527bbdb73d41c2da97172d7edd1bcefc89d6ea2d3cc8052a98428f6f3c"
_GENEPT_SHA = "e7dd48fbce3d6a4920ec505d7a127728e8703ae78900e06fc0d87ec0854c7d84"


def _rows(path, digest, genes, fields):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected feature cache checksum for {path.name}")
    result = {}
    with np.load(path, allow_pickle=False) as data:
        labels = data["genes"].astype(str)
        row = {g: i for i, g in enumerate(labels)}
        if len(row) != len(labels) or set(genes).difference(row):
            raise ValueError(f"Duplicate or missing gene IDs in {path.name}")
        ix = np.array([row[g] for g in genes], dtype=np.intp)
        for name, field, width in fields:
            source = data[field]
            if source.shape != (len(labels), width):
                raise ValueError(f"Unexpected shape for {name}: {source.shape}")
            x = np.ascontiguousarray(source[ix], dtype=np.float32)
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite requested rows in {name}")
            result[name] = x
    return result


def load_features(root, genes):
    """Return three untransformed float32 matrices in the requested gene order."""
    root = Path(root)
    base = root / "final_project/gcp_nextgen"
    genes = list(genes)
    with gzip.open(base / "identity_manifest.json.gz", "rt") as f:
        registry = json.load(f)
    dev = registry["development"]
    allowed = set(dev["primary"]) | set(dev["rescue"])
    held_out = set().union(*registry["holdouts"].values())
    if set(genes) - allowed or held_out.intersection(genes):
        raise ValueError("Requested genes must be primary or rescue development TFs")
    native = base / "cache/winner-inputs" / _NATIVE_ID / "native.npz"
    if not native.is_file():
        native = root / "final_project/validation/inputs/native.npz"
    result = _rows(
        native,
        _NATIVE_SHA,
        genes,
        [
            ("esmc6b", "esmc6b", 2560),
            ("esm3_struct", "esm3_struct", 5898),
        ],
    )
    genept = root / "data/processed/genept_embeddings.npz"
    result.update(_rows(genept, _GENEPT_SHA, genes, [("genept", "embeddings", 3072)]))
    return result
