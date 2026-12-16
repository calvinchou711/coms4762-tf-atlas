"""Check the five released validation forecasts with no test or cloud dependency."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from final_project.gcp_nextgen.hgnc_identity import audit_gene_identities
from .cohort import GCP, HERE, checked, identities, save, save_json
from .distance import Z, fit_batch, metrics, colored_cloud

INPUT = HERE / "inputs/clouds"
MODELS = ("cellflow", "state", "shared_template", "family_ridge", "three_input_krr")
ORIGINAL = ("exact_W2_squared", "sliced_W2_squared", "energy_distance", "rbf_MMD_squared")
RUN = "04f74ac2e9663629825b0b341d32e6e1130a14f6e5a80933b879be7bda313f91"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def approved():
    _, q, m = identities("primary")
    train, validation = (set(m["distribution"][role]) for role in ("train", "validation"))
    if (len(train), len(validation)) != (749, 161) or train & validation:
        raise ValueError("Invalid development roles")
    audit_gene_identities(train | validation, q)
    return train, validation, m["dbd_families"]


def export(source, dest):
    """Copy only sampled, de-identified coordinates and preserve source checksums."""
    train, validation, _ = approved()
    run = GCP / "stage5/artifacts/execution" / RUN
    registry = json.loads(checked(run / "completed_jobs.json",
                                  "80e2074629cda1ec6d371f6ac9ad539a1622b40b0eb16e890510c354a597b9d7").read_text())
    dest.mkdir(exist_ok=False, parents=True)
    manifest = {"source_sha256": {}, "inputs": {}}

    def payload(job, key):
        ref = registry[job]["outputs"][key]
        manifest["source_sha256"][job + "/" + key] = ref["sha256"]
        path = source / ref["sha256"]
        if not path.is_file():
            address = ref["uri"] + "#" + str(ref["generation"])
            path = run / "result_cache" / hashlib.sha256(address.encode()).hexdigest()
        return checked(path, ref["sha256"])

    jobs = {"validation": ("scvi-validation", "validation_latent.parquet"),
            "train": ("scvi-training", "train_latent.parquet"),
            "state": ("st-forecast", "forecast_latents.parquet"),
            "cellflow": ("cellflow", "forecast_latents.parquet")}
    jobs.update({model: ("controls", f"{model}/forecast_latents.parquet") for model in MODELS[2:]})
    for name, (job, key) in jobs.items():
        d = pd.read_parquet(payload(job, key))
        if name in ("train", "validation"):
            d = d[d.flow_sample & d.role.eq(name)]
        if set(d.gene) != (train if name == "train" else validation):
            raise ValueError("Unexpected gene roster")
        d = d[["gene", "batch", *Z]].reset_index(drop=True)
        d["batch"] = d.batch.astype(str)
        if name == "train":
            # The residual bank and shuffled folds both depend on the original
            # categorical gene ordering (e.g. BCL3 precedes BCL11A).
            manifest["training_gene_order"] = [
                g for g, _ in d.groupby("gene", observed=True, sort=True)
            ]
        d["gene"] = d.gene.astype(str)
        d.to_parquet(dest / (name + ".parquet"), index=False, compression="zstd")
    ref = pd.concat([pd.read_csv(payload("evaluation", f"{m}/distribution_per_tf.csv"),
                                 float_precision="round_trip").assign(model=m) for m in MODELS])
    save(ref[["model", "gene", "cells", *ORIGINAL]], dest, "stored_distances.csv.gz")
    manifest["original_grid"] = json.loads(payload("controls", "distribution_controls_receipt.json")
                                            .read_text())["batches"]
    for filename in [*(name + ".parquet" for name in jobs), "stored_distances.csv.gz"]:
        manifest["inputs"][filename] = sha(dest / filename)
    save_json(manifest, dest, "manifest.json")


def controls(training, val, families, originals, meta):
    """Reselect only within training. Reconstruct validation coordinates with the same residual draws."""
    ids = pd.Index(sorted(set(training.gene) | set(val.gene)))
    with np.load(checked(GCP / "stage5/reference_views.npz",
                         "17c927fc243689f3b8cde707795eb2872c2d01bd5a64d9a2752b5a60632325be"),
                 allow_pickle=False) as z:
        pos = pd.Index(z["genes"]).get_indexer(ids)
        if (pos < 0).any() or len(z["genes"]) != len(ids):
            raise ValueError("Unexpected training/validation features")
        views = [z[name][pos].astype(float) for name in ("esm2", "esmc", "genept")]
    order = meta["training_gene_order"]
    if set(order) != set(training.gene) or len(set(order)) != len(order):
        raise ValueError("Invalid training order")
    training = training.assign(gene=pd.Categorical(training.gene, categories=order, ordered=True))
    notes = {}
    for batch, tr in training.groupby("batch", observed=True):
        sizes = val[val.batch == batch].gene.value_counts().sort_index()
        query = ids.get_indexer(sizes.index)
        params, residuals, bounds, info = fit_batch(tr, ids, views, families, query, batch)
        info["archived_choice"] = meta["original_grid"][batch]["three_view_degree_alpha"]
        notes[batch] = info
        errors = {k: 0.0 for k in params}
        for i, (gene, n) in enumerate(sizes.items()):
            seed = int.from_bytes(hashlib.sha256(f"483|forecast|{batch}|{gene}".encode()).digest()[:8], "big")
            ix = np.random.default_rng(seed).choice(len(residuals), int(n), replace=False)
            for name in params:
                z = colored_cloud(params[name][i], residuals[ix], bounds)
                stored = originals[name].get_group((batch, gene))[Z].to_numpy()
                gap = np.max(np.abs(z - stored))
                errors[name] = max(float(gap), errors[name])
                np.testing.assert_allclose(z, stored, atol=1e-7, rtol=1e-7)
        notes[batch]["max_coordinate_difference"] = errors
    return notes


def run(out, pilot=False, inputs=INPUT):
    train, validation, families = approved()
    meta = json.loads(checked(inputs / "manifest.json",
        "ddce468087f88fe6783427b7bc41aacbb4106ba9e544dae25618a23b03748a20").read_text())

    def required(name):
        return checked(inputs / name, meta["inputs"][name])

    def read(name):
        df = pd.read_parquet(required(name + ".parquet"))
        if (set(df.gene) != (train if name == "train" else validation)
                or not np.isfinite(df[Z]).all().all() or not set(df.batch) <= {"0", "1"}
                or df.groupby("gene").size().max() > 500):
            raise ValueError("Invalid sampled latent table")
        return df

    t, v = read("train"), read("validation")
    rng = np.random.default_rng(483)
    directions = rng.normal(size=(32, 128))
    directions /= np.linalg.norm(directions, axis=0)
    ix = rng.choice(len(t), 2048, replace=False)
    bandwidth = float(np.median(pdist(t.iloc[ix][Z], "sqeuclidean")))
    old = pd.read_csv(required("stored_distances.csv.gz"), float_precision="round_trip")
    truth = old.set_index(["model", "gene"], verify_integrity=True)
    details, originals = [], {}
    for model in MODELS:
        pred = read(model)
        pd.testing.assert_series_equal(pred.groupby(["batch", "gene"]).size(),
                                       v.groupby(["batch", "gene"]).size())
        if model in MODELS[2:]:
            originals[model] = pred.groupby(["batch", "gene"])
        groups = pred.groupby("gene")
        for gene, actual in v.groupby("gene"):
            x = groups.get_group(gene)[Z].to_numpy()
            record = metrics(x, actual[Z].to_numpy(), directions, bandwidth)
            np.testing.assert_allclose([record[k] for k in ORIGINAL],
                                       truth.loc[(model, gene), list(ORIGINAL)].to_numpy(float),
                                       rtol=1e-10, atol=1e-11)
            if pilot:
                print("Pilot verified one archived validation cloud", flush=True)
                return
            details.append(dict(model=model, gene=gene, cells=len(x), **record))
        print(model, "161 validation TFs verified", flush=True)
    comparison = controls(t, v, families, originals, meta)
    df = pd.DataFrame(details)
    tab = df.groupby("model")[[*ORIGINAL, "rbf_MMD_squared_U"]].mean()
    save(df, out, "validation_distances.csv.gz")
    save(tab.reset_index(), out, "validation_distance_means.csv")
    save_json(dict(training_bandwidth_squared=bandwidth, validation_cells=len(v),
                   training_cells=len(t), refit=comparison), out, "validation_controls.json")
    print(tab.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--source", type=Path, help="Optional local SHA-keyed directory of original outputs")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        inputs = INPUT
        if args.source is not None:
            inputs = args.output / "cloud_inputs"
            export(args.source, inputs)
        run(args.output, args.pilot, inputs)
