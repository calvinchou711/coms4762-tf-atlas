"""Check submission hashes, splits, training choices and saved posteriors without CUDA."""

from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import solve
from threadpoolctl import threadpool_limits
if __package__:
    from .summarize import outcomes, predictions, summarize, CANDIDATES
else:
    from summarize import outcomes, predictions, summarize, CANDIDATES

HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def normalized(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def check(source, folder, *, provider=True):
    fit = json.loads((folder / "fit.json").read_text())
    if not __debug__:
        raise RuntimeError("Run without -O for all scientific checks")
    # The originally reported runs predate the degenerate-profile fallback.
    trainer = "train_dec13.py" if fit["code_sha256"] == digest(HERE / "train_dec13.py") else "train.py"
    for path, key in [(source, "input_sha256"), (HERE / trainer, "code_sha256"),
                      (folder / "predictions.npz", "output_sha256")]:
        if fit[key] != digest(path):
            raise ValueError(f"Digest mismatch for {path.name}")
    truth, subsets = outcomes(HERE.parent)
    outputs = predictions(HERE.parent, folder, truth)
    stats = summarize(truth, outputs, subsets)
    ref = stats.query("subset=='defined'").set_index("model").mean_affinity
    np.testing.assert_allclose(
        ref[["mean", "family", "krr", "krr_wide"]],
        [0.60929014, 0.61145149, 0.58998119, 0.61146065],
        atol=1e-7,
    )
    # Re-solve the selected kernels using NumPy/SciPy, independently of the PyTorch worker.
    with np.load(source, allow_pickle=False) as data:
        blocks = json.loads(str(data["splits"]))
        X = [data[v].astype(float) for v in ["esmc6b", "esm3_struct", "genept"]]
        genes, states, counts = data["genes"], data["states"], data["counts"]
    usable = counts.sum(axis=1) > 0
    col = truth.columns.get_indexer(states)
    evidence = []
    for block, row, scores in zip(
        blocks, fit["models"], fit["inner_scores"], strict=True
    ):
        f = np.array(block["train"])
        f = f[usable[f]]
        q = np.array(block["query"])
        assert (
            block["fold"] == row["fold"]
            and len(f) == row["n_train"]
            and len(q) == row["n_query"]
        )
        assert not np.intersect1d(f, q).size
        ix = truth.index.get_indexer(genes[q])
        assert ix.min() >= 0 and col.min() >= 0
        dims = len(f)
        y = np.sqrt(counts[f] / counts[f].sum(axis=1, keepdims=True))
        mean = y.mean(axis=0)
        grams = []
        for x in X:
            rows = normalized(
                (x[np.r_[f, q]] - x[f].mean(axis=0)) / x[f].std(axis=0).clip(min=1e-8)
            )
            grams.append(rows @ rows[:dims].T)
        costs = np.array(scores)
        grid = fit["kernel_grid"]
        for name in CANDIDATES:
            saved = outputs[name][np.ix_(ix, col)]
            if name.startswith("mlp"):
                offset = int(name == "mlp_trained")
                idx = len(grid) + offset + np.argmax(costs[len(grid) + offset :])
                epoch = fit["epochs"][idx - len(grid)]
                assert epoch == row[name]["epochs"]
                if epoch == 0:
                    np.testing.assert_allclose(
                        saved, outputs["mean"][np.ix_(ix, col)], atol=3e-7
                    )
            else:
                if name == "mkl":
                    idx = np.argmax(costs[: len(grid)])
                else:
                    j = ["esmc6b", "esm3_struct", "genept"].index(name)
                    idx = max(
                        (i for i, (_, w) in enumerate(grid) if w[j] == 1),
                        key=lambda i: costs[i],
                    )
                penalty, weights = grid[idx]
                assert (
                    row[name]["weights"] == weights and row[name]["penalty"] == penalty
                )
                raw = ((1 + sum(w * g for w, g in zip(weights, grams))) / 2) ** 2
                train_avg = raw[:dims].mean(axis=0)
                centered = (
                    raw - raw.mean(axis=1, keepdims=True) - train_avg + train_avg.mean()
                )
                coef = solve(
                    centered[:dims] + penalty * np.eye(dims), y - mean, assume_a="pos"
                )
                positive = (mean + centered[dims:] @ coef).clip(min=0)
                positive[~positive.any(axis=1)] = 1.
                prob = normalized(positive) ** 2
                np.testing.assert_allclose(saved, prob, rtol=1e-8, atol=1e-9)
                evidence.append(float(np.abs(saved - prob).max()))
            np.testing.assert_allclose(costs[idx], row[name]["inner_similarity"])
    report = dict(
        device=fit["device"],
        verified_kernel_fits=len(evidence),
        largest_kernel_discrepancy=max(evidence),
        folds=len(blocks),
        measured=len(subsets["defined"]),
        queries=len(truth),
    )
    if folder.name == "gcp" and provider:
        hardware = json.loads((folder / "hardware.json").read_text())
        assert hardware["gpu_name"] == fit["device"]
        runtime = json.loads(
            (
                HERE.parent / "gcp_nextgen/cloud/scvi_preinstalled_runtime.json"
            ).read_text()
        )
        assert runtime["sha256"] == (folder / "runtime_sha256.txt").read_text().strip()
        run = json.loads((folder / "run.json").read_text())
        assert run["state"] == "settled" and run["vm_and_disk_absent"]
        if run.get("provider") == "vertex-spot":
            assert run["provider_state"] == "JOB_STATE_SUCCEEDED"
    if folder.name == "gcp":
        if (HERE / "local/fit.json").is_file():
            local = json.loads((HERE / "local/fit.json").read_text())
            for key in ("code_sha256", "input_sha256"):
                assert fit[key] == local[key]
            assert local["output_sha256"] == digest(HERE / "local/predictions.npz")
            local_maps = predictions(HERE.parent, HERE / "local", truth)
            diff = {
                name: float(np.abs(local_maps[name] - outputs[name]).max())
                for name in CANDIDATES
            }
            report["local_max_abs_probability_difference"] = diff
            report["max_mean_similarity_difference"] = float(
                np.abs(
                    summarize(truth, local_maps, subsets).mean_affinity
                    - stats.mean_affinity
                ).max()
            )
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--dir", type=Path, default=HERE / "gcp")
    p.add_argument("--portable", action="store_true", help="Omit private provider provenance checks")
    args = p.parse_args()
    with threadpool_limits(2):
        check(args.source, args.dir, provider=not args.portable)
