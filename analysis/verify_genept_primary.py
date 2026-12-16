"""Verify the redistributed GenePT rows against the original Zenodo release.

Downloads the 574 MB primary archive if absent. The archive contains a filename
with a trailing period. Only a restricted NumPy data unpickler is permitted.
"""
from pathlib import Path
import hashlib
import json
import pickle
import zipfile
import numpy as np
if __package__:
    from .download_features import RAW, REVISION, download
else:
    from download_features import RAW, REVISION, download


class NumpyDataUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy.core.numeric", "_frombuffer"): np.core.numeric._frombuffer,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported type {module}.{name}")
        return allowed[(module, name)]


def main():
    path = RAW / "genept_original_v2.zip"
    download("https://zenodo.org/api/records/10833191/files/GenePT_emebdding_v2.zip/content", path,
             "6193575dcbd7bbf214c8ca3eb518cb3d13272443f98ecd6c26402411a7ca745e")
    with path.open("rb") as handle:
        md5 = hashlib.file_digest(handle, "md5").hexdigest()
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    if md5 != "3f6ce4317e3a0091978ae5cb8fbf05a3":
        raise ValueError("Primary archive MD5 mismatch")
    metadata = json.loads((RAW / "genept_metadata.json").read_text())
    with zipfile.ZipFile(path) as archive:
        member = next(name for name in archive.namelist() if "model_3_text.pickle" in name)
        with archive.open(member) as stream:
            primary_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if primary_hash != metadata["sources"][0]["sha256"]:
            raise ValueError("Primary member SHA-256 mismatch")
        with archive.open(member) as stream:
            original = NumpyDataUnpickler(stream).load()
    genes = json.loads((RAW / "genept_genes.json").read_text())
    matrix = np.load(RAW / "genept_embeddings.npy", mmap_mode="r")
    if len(genes) != len(set(genes)) or matrix.shape != (len(genes), 3072):
        raise ValueError("Misaligned GenePT features")
    missing, mismatches, largest = [], [], 0
    for i, gene in enumerate(genes):
        if gene not in original:
            missing.append(gene)
            continue
        row = np.asarray(original[gene], dtype=np.float32)
        if (row.shape != matrix[i].shape or not np.isfinite(row).all()
                or not np.isfinite(matrix[i]).all()):
            raise ValueError(f"Malformed vector for {gene}")
        if not np.array_equal(matrix[i], row):
            mismatches.append(gene)
            largest = max(largest, float(np.max(np.abs(matrix[i] - row))))
    record = {
        "record": "https://zenodo.org/records/10833191",
        "archive_bytes": path.stat().st_size,
        "archive_sha256": checksum,
        "archive_md5": md5, "redistribution_revision": REVISION,
        "original_model3_member": member, "original_model3_sha256": primary_hash,
        "redistribution_claimed_original_sha256": metadata["sources"][0]["sha256"],
        "exact_original_file_verified": True,
        "n_primary_gene_names": len(original), "n_redistributed_genes": len(genes),
        "n_missing_gene_names": len(missing),
        "n_numerically_mismatched_rows": len(mismatches),
        "max_absolute_float32_difference": largest,
        "all_redistributed_rows_equal_primary": not (mismatches or missing),
    }
    if mismatches or missing:
        raise ValueError("Redistributed embedding rows differ from the primary source")
    (RAW / "genept_primary_verification.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
