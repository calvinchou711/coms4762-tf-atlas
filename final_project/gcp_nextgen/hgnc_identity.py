"""Course copy of the shared numerical definitions from final_project/gcp_nextgen/hgnc_identity.py."""
# Full source SHA-256 0f45f8e8d9785f49832e0fb3ee4b807c953e2ef069ee514a556e07a76cea38a7
import csv
from pathlib import Path


RELEASE = (
    "https://storage.googleapis.com/public-download-files/hgnc/archive/archive/quarterly/"
    "tsv/hgnc_complete_set_2026-10-06.tsv?generation=1791293906485185"
)


RELEASE_SHA256 = "8bf6f686e640dbc864a346484626953621b0500d900d26cd085a35c2782d725d"


MODULE = Path(__file__).resolve().parent


MAP = MODULE / "metadata/hgnc_ids.csv"


def audit_gene_identities(dev_genes, quarantined_genes, *, path=MAP):
    """Check approved HGNC IDs across the boundary before allowing dev measurements."""
    with path.open() as stream:
        records = list(csv.DictReader(stream))
    canonical = {r["gene"]: r["hgnc_id"] for r in records}
    dev, quarantine = set(dev_genes), set(quarantined_genes)
    if len(canonical) != len(records) or not dev or not quarantine:
        raise ValueError("invalid identity map or empty cohort")
    if (dev | quarantine) - canonical.keys():
        raise ValueError("HGNC identity map is missing cohort entries")
    dev_ids = {canonical[g] for g in dev}
    quarantine_ids = {canonical[g] for g in quarantine}
    overlap = dev_ids & quarantine_ids
    if overlap:
        raise ValueError(f"{len(overlap)} HGNC identities shared across the boundary")
    if len(dev_ids) != len(dev) or len(quarantine_ids) != len(quarantine):
        raise ValueError("multiple input symbols refer to the same gene within a cohort")
    return len(dev_ids)
