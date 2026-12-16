"""Compare the frozen ESM-2 release to Roohani's original UCE archive on Figshare.

No model execution or remote writes. Download the pinned archive separately.
The large tensor file is streamed to a temporary file, never extracted by path.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
RECORD = "https://doi.org/10.6084/m9.figshare.24320806.v5"
URL = "https://ndownloader.figshare.com/files/42715213"
MEMBER = "protein_embeddings/Homo_sapiens.GRCh38.gene_symbol_to_embedding_ESM2.pt"
MD5 = "6756d7fa8348e0f70b5e5b11e324f023"
SHA256 = "a210e1cc7901513999b2bca3836ba9e2f203cd008be4e9a9d6412a2267de9748"


def digest(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def check(archive, root=ROOT):
    if digest(archive, "md5") != MD5:
        raise ValueError("Archive differs from the Figshare v5 file")
    with tempfile.TemporaryFile() as temp:
        with tarfile.open(archive, mode="r|gz") as tar:
            for entry in tar:
                if entry.name == MEMBER and entry.isfile():
                    with tar.extractfile(entry) as source:
                        for block in iter(lambda: source.read(1 << 22), b""):
                            temp.write(block)
                    break
            else:
                raise ValueError("Missing human protein table")
        temp.seek(0)
        counts = verify_rows(temp, root)
    return dict(record=RECORD, file=URL, archive_md5=MD5, member=MEMBER,
                member_sha256=SHA256, archive_bytes=archive.stat().st_size, **counts)


def verify_rows(stream, root=ROOT):
    """Compare all human rows to a known member without inferring archive provenance."""
    raw = root / "data/raw"
    metadata = json.loads((raw / "esm2_metadata.json").read_text())
    if SHA256 != metadata["sources"][0]["sha256"]:
        raise ValueError("Redistribution changed its source digest")
    stream.seek(0)
    if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
        raise ValueError("Primary and mirror human file hashes disagree")
    stream.seek(0)
    original = torch.load(stream, map_location="cpu", weights_only=True)
    for name in ("embeddings.npy", "genes.json"):
        if digest(raw / f"esm2_{name}") != metadata["files"][name]["sha256"]:
            raise ValueError(f"Local {name} differs from mirror")
    genes = json.loads((raw / "esm2_genes.json").read_text())
    matrix = np.load(raw / "esm2_embeddings.npy", mmap_mode="r")
    if len(genes) != len(set(genes)) or matrix.shape != (len(genes), 5120):
        raise ValueError("Bad redistributed identifiers or dimensions")
    for i, g in enumerate(genes):
        if not np.array_equal(matrix[i], np.asarray(original[g], dtype=np.float32).reshape(-1)):
            raise ValueError(f"Primary UCE row mismatch for {g}")
    pos = {g: i for i, g in enumerate(genes)}
    with np.load(root / "data/processed/esm2_embeddings.npz", allow_pickle=False) as saved:
        idx = [pos[g] for g in saved["genes"]]
        if len(set(idx)) != len(idx) or not np.array_equal(matrix[idx], saved["embeddings"]):
            raise ValueError("Processed table differs from verified redistribution")
    return dict(n_primary_gene_names=len(original), n_redistributed_genes=len(genes),
                n_processed_genes=len(idx), exact_file_match=True,
                all_rows_equal_float32=True, dimension=5120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(check(args.archive), indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)
