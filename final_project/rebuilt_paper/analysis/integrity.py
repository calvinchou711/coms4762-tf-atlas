"""Offline input checks that also run when Python assertions are disabled."""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify_inputs(directory=HERE):
    directory = Path(directory)
    expected = {}
    for line in (directory / "inputs.sha256").read_text().splitlines():
        digest, name = line.split()
        path = directory / name
        if path.resolve().parent != (directory / "inputs").resolve() or path in expected:
            raise ValueError("Unexpected or duplicate manifest path")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Input digest mismatch: {name}")
        expected[path] = digest
    if not expected or set(expected) != {
        p for p in (directory / "inputs").iterdir() if p.is_file()
    }:
        raise ValueError("Incomplete input manifest")


def preflight():
    verify_inputs()
