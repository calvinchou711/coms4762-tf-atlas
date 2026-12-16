"""Project numeric CSV exports with an unquoted gene key as their first field.

The source files contain one record per physical line and plain numeric fields.
Every mixed-cohort row is routed by its key before any measurement is decoded.
Callers resolve approved aliases in the identifier manifest first.
"""

import gzip
from pathlib import Path


def read_gene_rows(path, *, allowed_genes, quarantined_genes, columns):
    """Return exactly one projected row per explicitly allowed gene, or fail."""
    allowed = set(allowed_genes)
    quarantine = set(quarantined_genes)
    if not allowed or not quarantine:
        raise ValueError("both a development allowlist and a quarantine are required")
    if any(not isinstance(g, str) or not g or g.strip() != g for g in allowed | quarantine):
        raise ValueError("invalid gene identifier")
    if {g.casefold() for g in allowed} & {g.casefold() for g in quarantine}:
        raise ValueError("development allowlist intersects quarantine")
    keys = {g.encode("ascii"): g for g in allowed}
    columns = tuple(columns)
    if not columns or "gene" in columns or len(set(columns)) != len(columns):
        raise ValueError("specify the unique measurement columns to project")

    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    selected = []
    seen = set()
    with opener(path, "rb") as stream:
        header = stream.readline().rstrip(b"\r\n").decode("ascii").split(",")
        if header[0] != "gene" or len(set(header)) != len(header):
            raise ValueError("expected a unique header beginning with gene")
        positions = {column: header.index(column) for column in columns}
        for line in stream:
            end = line.find(b",")
            if end < 1 or b'"' in line[:end]:
                raise ValueError("invalid first-field gene ID in numeric table")
            gene = keys.get(line[:end])
            if gene is None:
                continue
            if gene in seen:
                raise ValueError("duplicate development gene in table")
            fields = line.rstrip(b"\r\n").split(b",")
            if len(fields) != len(header):
                raise ValueError("unexpected number of development measurement fields")
            values = {col: fields[i].decode("ascii") for col, i in positions.items()}
            selected.append({"gene": gene, **values})
            seen.add(gene)
    if seen != allowed:
        raise ValueError(f"{len(allowed - seen)} approved genes absent from the table")
    return selected
