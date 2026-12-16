"""Verify the TF Atlas course analysis offline. Never start cloud work or evaluate tests.

The default checks the saved evidence. --full reruns the development analyses
and refits the small models. --workspace additionally inspects local historical
receipts that are deliberately left out of the course data archive.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .cohort import (
    DEVELOPMENT,
    FINAL,
    GCP,
    HERE,
    RESULTS,
    ROOT,
    SAVED,
    checked,
    identities,
    load,
)

# Rebuilt separately from the source archives (see the data guide).
SOURCE_CHECKS = {
    "catalog_verification.json",
    "esm2_primary_verification.json",
    "geo_audit.json",
    "text_provenance.json",
    "text_flags.csv",
    "feature_keys.csv",
}
TASKS = (
    "geo",
    "esmc",
    "distribution",
    "effects",
    "bridge",
    "modalities",
    "ranking",
    "selection",
    "depth",
    "text_control",
    "relatedness",
    "transfer",
    "exchange",
    "labels",
    "clouds",
    "reliability",
    "allocation",
)
PLANS = {
    "LABEL_CHECKS.md": "c5c725e035f76cd12ec6d293b28f41f66a458f1c44134ad2d70689aba82c8367",
    "ALLOCATION_PLAN.md": "a6b49ba068d8e2ac44eb271775dedcc9dafc0ffc2bec452b4cf5a9cf8094cd06",
    "PLAN.md": "17ae5fcffa3e5c82055a70498c04ac3de2b8a4bea400bdedb5bb5c84c4e6d3b6",
    "CONTROLS.md": "876000c7472c4cd0a6a7eeb10eaabae1bf584da10e6d4c54b77967896868ee81",
    "RANKING_PLAN.md": "04a7370a2d20822e9902ff3743d8c0d8193ae6b47b22bb3ec7abf5a1d195792f",
    "TRANSFER_PLAN.md": "a5f3fad395e8be5917ede4c725bb40b4ab848abe4dd9e88df4b019e52713f6ae",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(path, root=ROOT):
    paths = set()
    for line in path.read_text().splitlines():
        digest, rel = line.split("  ", 1)
        p = root / rel
        if (
            not re.fullmatch("[a-f0-9]{64}", digest)
            or Path(rel).is_absolute()
            or ".." in Path(rel).parts
            or not p.resolve().is_relative_to(root)
            or p.is_symlink()
            or p in paths
        ):
            raise ValueError(f"Invalid checksum entry {rel}")
        checked(p, digest)
        paths.add(p)
    require(paths, "Empty data manifest")
    return paths


def close(observed, expected, precision=1e-10):
    np.testing.assert_allclose(
        observed, expected, rtol=0, atol=precision, equal_nan=False
    )


def read(name):
    return pd.read_csv(RESULTS / name, float_precision="round_trip")


def verify_distribution(d):
    from .distribution import PRED, split
    from .effects import matched_loss

    scores = read("distribution_predictions.csv.gz")
    require(len(scores) == 654 * 4 * 2 * 9, "Missing predictions")
    require(set(scores.gene) == set(d.genes), "Distribution roster mismatch")
    roles = read("distribution_splits.csv.gz")
    require(len(roles) == 654 * 20, "Incomplete distribution manifest")
    for (protocol, repeat), folds in d.folds.items():
        for k in range(5):
            part = roles[
                (roles.protocol == protocol)
                & (roles.repeat == repeat)
                & (roles.fold == k)
            ]
            idx = split(folds, d.families, protocol, repeat, k)
            for role, ids in zip(["train", "validation", "query"], idx, strict=True):
                np.testing.assert_array_equal(
                    part.gene[part.role == role], d.genes[ids]
                )
    hyper = read("distribution_tuning.csv.gz")
    require(
        len(hyper) == 1680 and hyper.selected.sum() == 840, "Unexpected tuning grid"
    )
    for _, g in hyper.groupby(["screen", "protocol", "repeat", "fold", "model"]):
        require(
            len(g) == 6
            and not g.duplicated(["seed", "decay"]).any()
            and g.selected.sum() == 3
            and g.loc[g.selected, "decay"]
            .eq(g.groupby("decay").cross_entropy.mean().idxmin())
            .all(),
            "Invalid validation choice",
        )
    metrics = read("distribution_metrics.csv")
    for (screen, protocol, r, model), g in scores.groupby(
        ["screen", "protocol", "repeat", "model"]
    ):
        g = g.sort_values("gene")
        np.testing.assert_array_equal(g.gene, d.genes)
        np.testing.assert_array_equal(g.fold, d.folds[protocol, r])
        p = g[PRED].to_numpy()
        y = getattr(d, screen)
        require(np.isfinite(p).all() and (p >= 0).all(), "Invalid probability")
        close(p.sum(1), 1, 4e-7)
        err = 100 * np.abs(p - y / y.sum(1, keepdims=True))
        row = metrics[
            (metrics.protocol == protocol)
            & (metrics.screen == screen)
            & (metrics.repeat == str(r))
            & (metrics.model == model)
        ]
        close(
            [row.mae_pp.item(), row.diff_mae_pp.item()], [err.mean(), err[:, 6:].mean()]
        )
    pooled = matched_loss(d, scores, "pooled")
    gains = [
        (pooled[tag]["training_mean"] - pooled[tag]["combined_mlp"])[:, 6:].mean()
        for tag in ("matched_random", "family_disjoint")
    ]
    close(gains, [0.043, 0.003], 0.0005)
    print(
        f"Distribution: {len(hyper):,} fits, {len(scores):,} prediction rows, rare-state gains {gains[0]:.5f} and {gains[1]:.5f} pp"
    )


def verify_allocations(d):
    """Independently check paired rosters, shared fits and the sensitivity table."""
    from .allocation import DESIGNS, FAMILY, METHODS, SCREENS, plans, summarize
    from .distribution import PRED

    meta = read("allocation_design.csv").set_index(["allocation", "fold", "protocol"])
    scores = read("allocation_predictions.csv.gz")
    roles = read("allocation_roles.csv.gz")
    tuning = read("allocation_tuning.csv.gz")
    require(
        len(meta) == 120
        and meta.index.is_unique
        and len(scores) == 156960
        and len(roles) == 78480
        and len(tuning) == 3528,
        "Incomplete sensitivity grid",
    )
    actual_roles = roles.groupby(["allocation", "fold", "protocol"])
    actual_scores = scores.groupby(["allocation", "fold", "protocol"])
    unique = {}
    for a, k, seed, original in plans(d):
        for protocol in DESIGNS:
            key = (a, k, protocol)
            train, valid, query = original[protocol]
            saved = meta.loc[key]
            fit = tuple(tuple(i) for i in original[protocol])
            ident = unique.setdefault(fit, len(unique))
            require(
                saved.fit == ident and saved.inner_seed == seed,
                "Incorrect cache or seed",
            )
            obs = actual_roles.get_group(key)
            require(
                obs.gene.is_unique and obs.fit.eq(ident).all(),
                "Duplicate role or stale fit",
            )
            for role, ix in zip(
                ("train", "validation", "query"), original[protocol], strict=True
            ):
                np.testing.assert_array_equal(obs.gene[obs.role == role], d.genes[ix])
            seen = np.isin(d.families[query], d.families[train]).sum()
            require(
                seen == saved.seen_queries and (protocol != FAMILY or seen == 0),
                "A family overlaps",
            )
            forecast = actual_scores.get_group(key)
            require(forecast.fit.eq(ident).all(), "Stale forecast")
            for (screen, model), z in forecast.groupby(["screen", "model"]):
                require(screen in SCREENS and model in METHODS, "Wrong method")
                np.testing.assert_array_equal(z.gene, d.genes[query])
                if model == "training_mean":
                    y = getattr(d, screen)[train]
                    ref = (y / y.sum(1, keepdims=True)).mean(0)
                    close(z[PRED], np.tile(ref, (len(query), 1)))
    require(
        len(unique) == 98 and set(tuning.fit) == set(unique.values()),
        "Changed fit count",
    )
    for _, block in tuning.groupby(["fit", "screen", "model"]):
        require(
            len(block) == 6 and not block.duplicated(["seed", "decay"]).any(),
            "Incomplete candidates",
        )
        decay = block.groupby("decay").cross_entropy.mean().idxmin()
        require(block.selected.eq(block.decay.eq(decay)).all(), "Wrong tuning decision")
    metrics, paired = summarize(d, scores)
    for table, target in [
        (metrics, "allocation_metrics.csv"),
        (paired, "allocation_effects.csv"),
    ]:
        pd.testing.assert_frame_equal(table, read(target), atol=1e-11, rtol=1e-11)
    r = paired.query(
        "screen=='pooled' and model=='combined_mlp' and reference=='training_mean'"
    )
    gains = r[r.metric == "diff_mae_pp"].set_index("comparison")
    close(
        gains.loc[[*DESIGNS, "gene_minus_family"], "gain"],
        [0.043, 0.005, 0.038],
        0.0005,
    )
    require(
        gains.loc["gene_minus_family", "minimum"] > 0
        and r.loc[r.metric.eq("mae_pp"), "maximum"].max() < 0,
        "Changed direction",
    )
    print(
        "12 paired partitions, 98 distinct splits, 3,528 fits and 156,960 predictions verified"
    )


def verify_repeatability():
    repeat = read("primary_repeatability.csv").set_index("cluster")
    close(repeat.loc[[6, 7], ["ap", "rho"]], [[0.905, 0.194], [0.878, 0.081]], 0.0005)
    depth = read("rescue_depth.csv").set_index("depth")
    close(depth.loc[["100", "50", "20"], "gain"], [0.224, 0.143, 0.075], 0.0005)
    same = json.loads((RESULTS / "recognition.json").read_text())
    require(
        [same[f"first_of_{n}"] for n in [12, 72, 157]] == [10, 6, 5],
        "Incorrect first matches",
    )
    actual = same["within_family"]
    require(
        actual["assignments_ge"] == 2 and actual["assignments"] == 1440,
        "Wrong reassignment count",
    )
    close([actual["same"], actual["reassigned"]], [0.818, 0.580], 0.0005)


def verify_ap(d):
    hits = d.primary[:, 6:8] / d.primary.sum(1, keepdims=True) >= 0.1
    np.testing.assert_array_equal(hits.sum(0), [25, 8])
    for filename, models, table in [
        (
            "primary_scores.csv.gz",
            ["KRR", "family_ridge", "prefix3"],
            "primary_ranking.csv",
        ),
        (
            "bridge_predictions.csv.gz",
            ["combined_mlp", "fixed_2", "fixed_3"],
            "bridge.csv",
        ),
    ]:
        raw = read(filename)
        if "pooling" in raw:
            raw = raw[raw.pooling.eq("raw")]
        saved = read(table).query("pooling=='raw'")
        for (scheme, r), folds in d.folds.items():
            for model in models:

                def subset(frame):
                    return frame[
                        (frame.protocol == scheme)
                        & (frame.repeat == r)
                        & (frame.model == model)
                    ]

                pred = subset(raw).sort_values("gene")
                np.testing.assert_array_equal(pred.gene, d.genes)
                np.testing.assert_array_equal(pred.fold, folds)
                aps = [
                    average_precision_score(hits[:, j], pred[col])
                    for j, col in enumerate(["pred6", "pred7"])
                ]
                close(
                    subset(saved)[["ap6", "ap7", "macro_ap"]].to_numpy(),
                    [[*aps, np.mean(aps)]],
                )
        out = (
            saved.groupby(["model", "protocol"])
            .macro_ap.mean()
            .unstack()
            .loc[models, ["matched_random", "family_disjoint"]]
        )
        print("Mean cluster 6/7 AP by split\n" + out.round(5).to_string())
        if table == "primary_ranking.csv":
            close(out.loc["KRR"], [0.390, 0.038], 0.0005)
            close(out.loc["prefix3"], [0.375, 0.019], 0.0005)
            gaps = (
                read("primary_split_gaps.csv")
                .set_index(["model", "pooling"], verify_integrity=True)
                .sort_index()
            )
            values = (
                read(table)
                .groupby(["model", "pooling", "protocol"])
                .macro_ap.mean()
                .unstack()[["matched_random", "family_disjoint"]]
                .sort_index()
            )
            require(
                len(gaps) == 35
                and gaps.index.equals(values.index)
                and gaps.draws.eq(2000).all()
                and gaps.valid.eq(1910).all()
                and gaps.low.le(gaps.high).all()
                and np.isfinite(gaps.to_numpy()).all(),
                "Incomplete paired split intervals",
            )
            close(gaps[["gene_ap", "family_ap"]], values)
            close(
                gaps.gene_minus_family, values.matched_random - values.family_disjoint
            )
            # The same three-input result appears in the independent companion.
            close(
                gaps.loc[("KRR", "raw"), ["gene_minus_family", "low", "high"]],
                [0.35145165, 0.12554152, 0.46437376],
                5.1e-9,
            )
            print(
                "Checked 35 paired split contrasts, including 1,910 usable family draws"
            )
        else:
            close(out.loc["combined_mlp"], [0.267, 0.024], 0.0005)
            close(out.loc["fixed_2"], [0.267, 0.039], 0.0005)


def verify_saved(workspace=False):
    from .history_summary import verify as verify_history
    from .selection import replay

    for rel, digest in PLANS.items():
        checked(HERE / rel, digest)
    paths = manifest(HERE / "data.sha256")
    require(
        {p for p in paths if p.parent == RESULTS}
        == {p for p in RESULTS.iterdir() if p.is_file()},
        "Incomplete results manifest",
    )
    d = load()
    rescue, q, m = identities("rescue")
    require(
        len(set(d.families)) == 43 and len(rescue) == 163 and len(q) == 635,
        "Unexpected cohort",
    )
    for name in ["family", "primary", "rescue", "shared_ng"]:
        identities(name)
    require(
        not set.intersection(
            set.union(*(set(g) for g in m["development"].values())), q
        ),
        "Holdouts in development",
    )
    print(
        f"Checked {len(paths)} data files, {len(PLANS)} analysis plans and {len(q)} excluded genes"
    )
    verify_history(workspace)
    verify_distribution(d)
    verify_ap(d)
    verify_allocations(d)
    verify_repeatability()
    scopes = read("adjustment_scope.csv")
    require(
        scopes.scope.value_counts().to_dict()
        == {"inner": 115, "outer": 10, "development": 2}
        and scopes.gained.eq(0).all()
        and scopes.lost.eq(0).all()
        and (scopes.prior == scopes.new).all()
        and (scopes.tests == 3 * scopes.genes).all(),
        "Development correction changed the labels",
    )
    print("Rescue adjustment checked for both development panels and 125 training sets")
    receipt, _ = replay()
    require(
        receipt == json.loads((RESULTS / "selection_replay.json").read_text()),
        "Decision mismatch",
    )
    transfer = read("transfer_scores.csv.gz").query("pooling=='raw'")
    shared = transfer[transfer.panel == "b_rescue"]
    all_a = transfer[transfer.panel == "a_rescue"]
    require(
        set(all_a.gene) == set(rescue) and set(shared.gene) < set(all_a.gene),
        "Rescue roster",
    )
    for panel, part in [
        ("a_rescue", all_a),
        ("a_on_b", all_a[all_a.gene.isin(shared.gene)]),
        ("b_rescue", shared),
    ]:
        require(
            part.gene.is_unique
            and part.hit.sum() == 16
            and len(part) == (163 if panel == "a_rescue" else 141),
            "Rescue labels",
        )
        table = read("transfer_summary.csv").query(
            "panel==@panel and pooling=='raw' and unit=='family'"
        )
        for row in table.itertuples():
            close(average_precision_score(part.hit, part[row.model]), row.AP)
        print(
            panel,
            "nested AP",
            round(average_precision_score(part.hit, part.rescue_nested), 5),
        )
    cloud = read("validation_distances.csv.gz")
    require(
        not cloud.duplicated(["gene", "model"]).any()
        and len(cloud) == 805
        and not set(cloud.gene) & q
        and set(cloud.gene) == set(m["distribution"]["validation"]),
        "Incorrect validation forecasts",
    )
    means = cloud.drop(columns=["gene", "cells"]).groupby("model").mean()
    require(means.idxmin().eq("shared_template").all(), "Distance summary disagrees")
    pd.testing.assert_frame_equal(
        means,
        read("validation_distance_means.csv").set_index("model"),
        rtol=1e-11,
        atol=1e-12,
    )
    print("Selection and 805 validation clouds verified")
    return {p.name for p in paths if p.parent == RESULTS} - SOURCE_CHECKS


def compare_json(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        require(a.keys() == b.keys(), "JSON keys differ")
        for key in a:
            compare_json(a[key], b[key])
    elif isinstance(a, list) and isinstance(b, list):
        for u, v in zip(a, b, strict=True):
            compare_json(u, v)
    elif type(a) is float and type(b) is float:
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10, equal_nan=False)
    else:
        require(type(a) is type(b) and a == b, "JSON mismatch")


def compare(actual, expected):
    if actual.read_bytes() == expected.read_bytes():
        return True
    if actual.suffix == ".json":
        compare_json(json.loads(actual.read_bytes()), json.loads(expected.read_bytes()))
    else:
        a, b = (
            pd.read_csv(path, float_precision="round_trip")
            for path in (actual, expected)
        )
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-10)
    return False


def refit_kernels():
    from final_project.rebuilt_paper.analysis.replay import reconstruct
    from .exchange import exchange_data

    grid = pd.read_csv(SAVED / "kernel_model_selection.csv")
    fits = reconstruct(exchange_data(), load().scores, grid)
    require(
        len(fits) == 60 and fits.max_prediction_error.max() < 1e-8,
        "Historical KRR replay",
    )
    print(
        f"Matched design: 320 inner APs, 40 kernels, 20 linear fits. Maximum discrepancy {fits.max_prediction_error.max():.3g}"
    )


def run_full(temp, expected, workspace):
    out = temp / "results"
    env = {
        **os.environ,
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    for name in TASKS:
        print(f"Running {name}", flush=True)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "final_project.validation." + name,
            "--output",
            str(out),
        ]
        if name in ("effects", "bridge", "modalities", "labels"):
            cmd += ["--input", str(out)]
        log = temp / (name + ".log")
        with log.open("wb") as stream:
            status = subprocess.run(
                cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT
            )
        if status.returncode:
            raise RuntimeError(
                f"{name} failed\n" + log.read_text(errors="replace")[-3000:]
            )
    require(
        set(p.name for p in out.iterdir()) == expected,
        "Incomplete set of regenerated files",
    )
    identical = 0
    for name in sorted(expected):
        try:
            identical += compare(out / name, RESULTS / name)
        except (AssertionError, ValueError) as err:
            raise ValueError(f"Replay differs on {name}") from err
    print(f"{len(expected)} result files verified, {identical} byte-exact")
    refit_kernels()
    from final_project.lineage_gpu.replay import replay

    replay(temp / "fine", provider=workspace)
    compare(
        temp / "fine/device_comparison.csv", FINAL / "lineage_gpu/device_comparison.csv"
    )
    print("Fine profiles checked against separate CPU and GPU values")


def workspace_checks(temp):
    from .project_inputs import project
    from final_project.gcp_nextgen.freeze import evaluation_status
    from final_project.gcp_nextgen.stage4 import oof_audit

    historical = checked(
        HERE / "historical.sha256",
        "715535221b6b305629040284b18e8e13bbfc144133d95e1c0567c7548dc572ab",
    )
    require(len(manifest(historical)) == 377, "Missing historical files")
    status = evaluation_status(
        GCP
        / "frozen"
        / "117e3b47a7f6d81fd492cde78007df381714eb8b10ae74e125680ff3edc69ec5"
    )
    require(
        status["state"] == "complete"
        and status["cohorts"] == ["initial_rescue", "low_rescue"],
        "Unexpected historical status",
    )
    audit = oof_audit.replay(
        json.loads((oof_audit.CONTROL / "latest.json").read_bytes())
    )
    summary = audit["summary"]
    require(
        audit["status"] == "complete"
        and summary["verified_outer_scopes"] == 73
        and summary["verified_prediction_rows"] == 89650
        and summary["failures"] == 0,
        "Incomplete hosted prediction evidence",
    )
    project(temp / "projection")
    for source in DEVELOPMENT.iterdir():
        require(
            source.read_bytes() == (temp / "projection" / source.name).read_bytes(),
            "Projection mismatch",
        )
    print(
        "Workspace: 377 original files, sealed markers, 73 signed folds and count projection verified"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--full",
        action="store_true",
        help="Recompute development results in a temporary folder",
    )
    p.add_argument(
        "--workspace",
        action="store_true",
        help="Require local historical caches and signed receipts",
    )
    p.add_argument("--keep", type=Path, help="Keep fresh output in this new directory")
    args = p.parse_args()
    if not __debug__:
        p.error(
            "Use the ordinary Python interpreter to enable downstream roster checks"
        )
    if args.workspace and not (HERE / "historical.sha256").is_file():
        p.error(
            "--workspace requires the original local receipts. Omit it in the course copy."
        )
    if args.keep:
        args.keep = args.keep.resolve()
        args.keep.mkdir(parents=True, exist_ok=False)
    ctx = (
        contextlib.nullcontext(args.keep)
        if args.keep
        else tempfile.TemporaryDirectory(prefix="tf-atlas-replay-")
    )
    with ctx as name, threadpool_limits(limits=1):
        expected = verify_saved(args.workspace)
        if args.workspace:
            workspace_checks(Path(name))
        if args.full:
            run_full(Path(name), expected, args.workspace)
    print("Verification passed")


if __name__ == "__main__":
    main()
