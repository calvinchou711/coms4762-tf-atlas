"""Restore the five pinned HopTF files used in the course replay."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .download_features import download


ROOT = Path(__file__).resolve().parents[1]
DESTINATION = Path("results/feature_research/sources")
REVISION = "32850ce0426d4331ce5ce97df9a01503c2777aa2"
BASE = (
    f"https://huggingface.co/datasets/pvd232/HopTF/resolve/{REVISION}"
    "/processed/protein_embeddings/tf_atlas_morf_isoforms_esmc_600m"
)
FILES = (
    "metadata/tf_atlas_morf_isoform_manifest.json",
    "metadata/tf_atlas_morf_isoform_protein_sequences.json",
    "metadata/tf_atlas_morf_isoform_vocab.json",
    "tf_atlas_morf_isoforms_esmc_600m_mean_non_special.npy",
)


def restore_manifest(path, expected):
    """Match the course copy, which omits the upstream terminal newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with TemporaryDirectory(dir=path.parent) as scratch:
            source = Path(scratch) / "MANIFEST.json"
            download(
                f"{BASE}/MANIFEST.json",
                source,
                "7921caabad8601a324ef3a6577fce1957257143c7ac8cf010e5dafa20315bdaa",
            )
            payload = source.read_bytes().removesuffix(b"\n")
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("SHA-256 mismatch for the course HopTF manifest")
            source.write_bytes(payload)
            try:
                os.link(source, path)
            except FileExistsError:
                pass
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Unexpected existing HopTF manifest")


def main():
    manifest = ROOT / "final_project/validation/data.sha256"
    checksums = {
        path: checksum
        for line in manifest.read_text().splitlines()
        for checksum, path in [line.split("  ", 1)]
    }
    relative = DESTINATION / "MANIFEST.json"
    restore_manifest(ROOT / relative, checksums[relative.as_posix()])
    for name in FILES:
        relative = DESTINATION / Path(name).name
        download(f"{BASE}/{name}", ROOT / relative, checksums[relative.as_posix()])


if __name__ == "__main__":
    main()
