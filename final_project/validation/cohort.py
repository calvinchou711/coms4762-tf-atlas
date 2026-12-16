"""Only admit predeclared development rows. Authenticate inputs before loading them."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from final_project.gcp_nextgen.guarded_table import read_gene_rows
from final_project.gcp_nextgen.hgnc_identity import audit_gene_identities

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FINAL = HERE.parent
GCP = FINAL / "gcp_nextgen"
SAVED = FINAL / "rebuilt_paper/analysis/inputs"
RESULTS = HERE / "results"
DEVELOPMENT = HERE / "inputs/development"
CLUSTERS = list(map(str, range(9)))


def checked(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Input changed: {path}")
    return path


def identities(cohort):
    source = checked(GCP / "identity_manifest.json.gz",
                     "d7adbfe70a0bdffc94ea6b59e5b83c2a9617bdc197756db0749ee31b0a261271")
    with gzip.open(source) as f:
        manifest = json.load(f)
    quarantine = set().union(*manifest["holdouts"].values())
    genes = manifest["development"][cohort]
    mapping = checked(GCP / "metadata/hgnc_ids.csv",
                      "312d3ca88fdffb8a20467e31c938d083ffd6293023e96e2b67403988e84bda1f")
    if (genes != sorted(set(genes)) or len(quarantine) != 635
            or audit_gene_identities(genes, quarantine, path=mapping) != len(genes)):
        raise ValueError("Roster or quarantine changed")
    return np.array(genes), quarantine, manifest


def counts(genes, quarantine, *, originals=False):
    def project(filename, digest, *, allow_absent=False):
        if originals:
            path = checked(ROOT / "data/processed" / filename, digest)
        elif allow_absent:
            path = checked(DEVELOPMENT / "rescue.csv",
                           "4985a349816bc48ead5781ebefc91ab1340ba436259de08ca577c8d021e2cc52")
        else:
            path = checked(DEVELOPMENT / "pooled.csv",
                           "9d943cab35f72e5b16e5b529872dcc6a07861c976198e57f9639069448875431")
        if len(genes) != len(set(genes)) or not len(genes):
            raise ValueError("Empty or repeated requested gene")
        allowed = set(genes)
        if allow_absent:
            with path.open("rb") as stream:
                available = {line.partition(b",")[0].decode("ascii") for line in stream}
            allowed &= available
        data = read_gene_rows(path, allowed_genes=allowed, quarantined_genes=quarantine,
                              columns=CLUSTERS)
        frame = pd.DataFrame(data).set_index("gene").reindex(genes, fill_value="0")
        a = frame[CLUSTERS].to_numpy(dtype=np.int64)
        if (a < 0).any():
            raise ValueError("Negative counts")
        return a
    pooled = project("gene_cluster_counts_all.csv",
                     "14d90b18add87d1a90b2298b717cf87326b61277316472e0ce674b20210305ec")
    rescue = project("gene_cluster_counts_batch1.csv",
                     "49457f6b7f11d899d99e05be91983fd2c0447b275ee8df8bed2db10dd52fdfe3",
                     allow_absent=True)
    if (pooled < rescue).any() or (pooled.sum(1) <= 0).any():
        raise ValueError("Inconsistent screen counts")
    return pooled, pooled - rescue


def context():
    """Library IDs and historical discovery counts, without individual test labels."""
    return json.loads(checked(DEVELOPMENT / "context.json",
                              "16f0bb08b6f1c6631735af04459df01a5388466c6d937e0dae56d7f7abd55732").read_bytes())


def check_folds(folds, families):
    sizes = None
    expected = {("family_disjoint", 0)} | {("matched_random", r) for r in range(3)}
    if set(folds) != expected:
        raise ValueError("Incomplete split grid")
    for (protocol, _), ids in folds.items():
        if len(ids) != len(families) or set(ids) != set(range(5)):
            raise ValueError("Incomplete fold assignment")
        counts = np.bincount(ids)
        if sizes is not None and not np.array_equal(sizes, counts):
            raise ValueError("Unmatched fold sizes")
        sizes = counts
        if protocol == "family_disjoint":
            if any(len(set(ids[families == label])) != 1 for label in set(families)):
                raise ValueError("Family crosses the outer split")


@dataclass(frozen=True)
class Cohort:
    genes: np.ndarray
    families: np.ndarray
    pooled: np.ndarray
    primary: np.ndarray
    features: dict
    folds: dict
    scores: pd.DataFrame


def load():
    genes, quarantine, manifest = identities("family")
    if len(genes) != 654 or any(len(manifest["dbd_families"][g]) != 1 for g in genes):
        raise ValueError("Expected the 654 single-family TFs")
    families = np.array([manifest["dbd_families"][g][0] for g in genes])
    pooled, primary = counts(genes, quarantine)
    if (primary.sum(1) < 50).any():
        raise ValueError("Invalid primary depth")
    features = {}
    with np.load(checked(SAVED / "features.npz",
                         "b850c819e9b982db21802d0cd69eb5656e57944559c38f40b54ae2bd83294422"),
                 allow_pickle=False) as z:
        np.testing.assert_array_equal(z["genes"], genes)
        for name, width in [("esm2", 5120), ("genept", 3072), ("esmc", 1152)]:
            x = z[name]
            if x.shape != (len(genes), width) or not np.isfinite(x).all():
                raise ValueError(f"Invalid {name} matrix")
            features[name] = x
    scores = pd.read_csv(checked(FINAL / "driver_validation/family_matched_predictions.csv.gz",
                                 "bbb232e4a02d09629cfd83c02a7eb2c25b8f4d20beeece331f4990898a0ed45b"),
                         float_precision="round_trip")
    folds = {}
    for key, z in scores[scores.model == "krr_3mod"].groupby(["protocol", "repeat"]):
        z = z.sort_values("gene")
        np.testing.assert_array_equal(z.gene, genes)
        np.testing.assert_array_equal(z.family, families)
        folds[key] = z.fold.to_numpy()
    check_folds(folds, families)
    return Cohort(genes, families, pooled, primary, features, folds, scores)


@contextmanager
def new_file(out, name):
    """Publish complete files only. Never replace the reference or a prior fit."""
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("Expected a single output filename")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    target = out / name
    if target.is_symlink() or target.exists():
        raise FileExistsError(f"Use a new --output directory, {target} already exists")
    with tempfile.TemporaryDirectory(dir=out, prefix=".atlas-") as directory:
        tmp = Path(directory) / name
        yield tmp
        os.link(tmp, target)


def save(frame, out, name):
    with new_file(out, name) as path:
        frame.to_csv(path, index=False,
                     compression={"method": "gzip", "mtime": 0} if name.endswith(".gz") else None)


def save_json(info, out, name):
    with new_file(out, name) as path:
        path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
