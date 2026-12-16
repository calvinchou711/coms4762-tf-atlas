"""Check the fine-state comparison and report CPU, laptop GPU and A100 separately."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .prepare import prepare
from .summarize import outcomes, predictions, summarize
from .train import main as fit
from .verify import HERE, check, digest

FITS = {
    "gcp": "3072d00da74fb3745c572f13280f827fbe5f8a18d27ef9ad0d08c2202e61da32",
    "local": "5229a6854955fca6c42d9c507a632b91ce832ada622f57a1d87028aa8b8f1f2e",
}


def comparison(cpu):
    truth, subsets = outcomes(HERE.parent)
    joined = []
    for label, path in [
        ("a100", HERE / "gcp"),
        ("laptop_gpu", HERE / "local"),
        ("cpu", cpu),
    ]:
        cfg = json.loads((path / "fit.json").read_bytes())
        if label != "cpu" and digest(path / "fit.json") != FITS[path.name]:
            raise ValueError("Historical inputs or choices have changed")
        if cfg["output_sha256"] != digest(path / "predictions.npz"):
            raise ValueError("Missing or stale prediction archive")
        if (cfg["device"] == "CPU") != (label == "cpu"):
            raise ValueError("Device mismatch")
        for method, expected in [("mlp", 0), ("mlp_trained", 5)]:
            if [x[method]["epochs"] for x in cfg["models"]] != [expected] * 5:
                raise ValueError("Unexpected neural checkpoint choice")
        summary = summarize(truth, predictions(HERE.parent, path, truth), subsets)
        joined.append(
            summary.set_index(["subset", "n_tfs", "model"]).mean_affinity.rename(label)
        )
    scores = pd.concat(joined, axis=1).reset_index()
    core = ~scores.model.str.startswith("mlp")
    np.testing.assert_allclose(scores.a100[core], scores.cpu[core], atol=1e-12, rtol=0)
    np.testing.assert_allclose(scores.a100, scores.laptop_gpu, atol=2e-8, rtol=0)
    scores["cpu_minus_a100"] = scores.cpu - scores.a100
    return scores


def replay(directory, *, provider=False):
    directory.mkdir(parents=True, exist_ok=False)
    payload = directory / "fine.npz"
    cpu = directory / "cpu"
    prepare(payload)
    check(payload, HERE / "gcp", provider=provider)
    fit(payload, cpu, "cpu")
    check(payload, cpu)
    table = comparison(cpu)
    table.to_csv(directory / "device_comparison.csv", index=False)
    print(
        table[table.model.isin(["mlp_trained", "mean", "family"])].to_string(
            index=False
        )
    )
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, help="A fresh output directory")
    p.add_argument(
        "--provider",
        action="store_true",
        help="Check the original local cloud receipts as well",
    )
    args = p.parse_args()
    with threadpool_limits(limits=2):
        replay(args.directory, provider=args.provider)
