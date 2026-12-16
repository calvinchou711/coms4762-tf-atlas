"""Download fixed public gene representations and the Lambert TF catalog.

The NumPy embedding tables are a human-filtered redistribution with recorded
source provenance. They are pinned to an immutable Hugging Face revision and
their downloaded bytes are verified against the release metadata. For independent
source archive checks, see verify_esm2_primary.py and verify_genept_primary.py.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import requests
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
REVISION = "379bd319f295aafdfb98bbeda534fba92baa9085"
BASE = f"https://huggingface.co/datasets/weililab/perturbation-embeddings/resolve/{REVISION}"


def download(url, path, expected_sha=None):
    """Never publish a partial download or replace an existing input."""
    import os
    import tempfile

    def checksum(p):
        with p.open("rb") as f:
            value = hashlib.file_digest(f, "sha256").hexdigest()
        if expected_sha and value != expected_sha:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        return value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            temporary = Path(td) / "download"
            with requests.get(url, stream=True, timeout=(30, 180)) as response:
                response.raise_for_status()
                with temporary.open("wb") as output:
                    for chunk in response.iter_content(8 * 1024 * 1024):
                        output.write(chunk)
            checksum(temporary)
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass  # Another writer won. Verify its bytes before returning.
    digest = checksum(path)
    print(path.name, path.stat().st_size, digest, flush=True)
    return digest


def embedding(kind):
    # Keep prefix names convenient for inspection and avoid executable pickle.
    metadata_path = RAW / f"{kind}_metadata.json"
    metadata_sha = {
        "esm2": "482e9fa8e60dde1a7399d3da7706f937f4e8b25708dcdd891de55a2daaa339e3",
        "genept": "c9034bcdbae2b3e123acd20d000ba6f273647f7f0b0208bf45c3d286fc1378a5",
    }
    download(f"{BASE}/{kind}/metadata.json", metadata_path, metadata_sha[kind])
    metadata = json.loads(metadata_path.read_text())
    for name in ["genes.json", "embeddings.npy"]:
        download(
            f"{BASE}/{kind}/{name}", RAW / f"{kind}_{name}",
            metadata["files"][name]["sha256"],
        )
    return {"kind": kind, "revision": REVISION, "metadata": metadata}


def main():
    download(
        "https://humantfs.ccbr.utoronto.ca/download/v_1.01/DatabaseExtract_v_1.01.csv",
        RAW / "lambert_database_v1_01.csv",
        "5438940ddef71b6fb8017af609e7599338159f47e2e03ca0439dc0711a8d4cc9",
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        records = list(executor.map(embedding, ["esm2", "genept"]))
    (RAW / "feature_sources.json").write_text(json.dumps(records, indent=2))
    subset_features()


def subset_features():
    """Exact-symbol joins to the gene-level TF Atlas metadata.

    No fuzzy gene-name matching is used. Missing Lambert annotations get an
    explicit Unknown feature so the family baseline retains the same genes.
    """
    processed = ROOT / "data" / "processed"
    metadata = processed / "remote_obs.csv.gz"
    if not metadata.exists():
        print("TF Atlas cell metadata unavailable; skipping feature subset.")
        return
    obs = pd.read_csv(metadata, usecols=["TF"])
    # The original atlas encodes perturbations as TFORF<number>-<gene symbol>.
    valid = obs["TF"].str.match(r"^TFORF[0-9]+-", na=False)
    if not valid.all() or obs.empty:
        raise ValueError("Malformed atlas construct identifiers")
    genes_per_cell = obs.loc[valid, "TF"].str.split("-", n=1).str[1]
    # Fluorescent-protein constructs share the TFORF prefix but are controls.
    genes_per_cell = genes_per_cell[~genes_per_cell.isin(["GFP", "mCherry"])]
    counts = genes_per_cell.value_counts().sort_index()
    genes = counts.index.to_numpy(dtype=str)
    lambert = pd.read_csv(RAW / "lambert_database_v1_01.csv")
    if lambert["HGNC symbol"].isna().any() or not lambert["HGNC symbol"].is_unique:
        raise ValueError("Expected one catalog record per gene")
    family = lambert.set_index("HGNC symbol")["DBD"].to_dict()
    table = pd.DataFrame({"gene": genes, "family": [family.get(g, "Unknown") for g in genes]})
    table["family"] = table["family"].fillna("Unknown")
    table.to_csv(processed / "tf_families.csv", index=False)
    coverage = {"n_tf_genes": int(len(genes)), "n_tf_genes_min50": int((counts >= 50).sum())}
    for kind in ["esm2", "genept"]:
        all_genes = json.loads((RAW / f"{kind}_genes.json").read_text())
        lookup = {gene: i for i, gene in enumerate(all_genes)}
        if len(lookup) != len(all_genes):
            raise ValueError(f"Duplicate {kind} symbols")
        keep = np.array([g for g in genes if g in lookup])
        missing = sorted(set(genes) - set(keep))
        matrix = np.load(RAW / f"{kind}_embeddings.npy", mmap_mode="r")
        if matrix.shape != (len(lookup), {"esm2": 5120, "genept": 3072}[kind]) or not keep.size:
            raise ValueError(f"Invalid {kind} feature dimensions or empty join")
        subset = matrix[[lookup[g] for g in keep]]
        if not np.isfinite(subset).all():
            raise ValueError(f"Nonfinite {kind} vector")
        np.savez_compressed(processed / f"{kind}_embeddings.npz", genes=keep, embeddings=subset)
        coverage[kind] = {
            "n_matched": int(len(keep)), "n_missing": len(missing),
            "n_matched_min50": int((counts.loc[keep] >= 50).sum()),
            "dimension": int(matrix.shape[1]), "missing_genes": missing,
        }
    coverage["lambert"] = {
        "n_annotated": int(np.isin(genes, lambert["HGNC symbol"]).sum()),
        "n_known_dbd": int((table["family"] != "Unknown").sum()),
        "n_known_dbd_min50": int((table.set_index("gene").loc[counts[counts >= 50].index, "family"] != "Unknown").sum()),
        "n_family_categories": int(table["family"].nunique()),
    }
    coverage["n_both_embeddings"] = len(set(json.loads((RAW / "esm2_genes.json").read_text())) &
                                        set(json.loads((RAW / "genept_genes.json").read_text())) & set(genes))
    (processed / "feature_coverage.json").write_text(json.dumps(coverage, indent=2))
    print(json.dumps(coverage, indent=2), flush=True)


if __name__ == "__main__":
    main()
