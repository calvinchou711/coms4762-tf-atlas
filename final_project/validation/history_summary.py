"""Reconcile historical summaries without recomputing individual holdout scores.

The course copy contains the aggregate summaries and six model coefficients.
Only the local --workspace check opens the verified model archive, reading the
decision description and fitted weights. It never loads query scores.
"""

import io
import json
import tarfile

import numpy as np
import pandas as pd

from .cohort import FINAL, GCP, HERE, ROOT, SAVED, checked

DECISION = "117e3b47a7f6d81fd492cde78007df381714eb8b10ae74e125680ff3edc69ec5"
FIT_SHA256 = "071b7efdf5d2666fa1858898b22795d1e8f58559aca64b36bcb16caf53fc8602"
HELD_SHA256 = "832c6080663299df240a69ebe7ec5c56953124e42fe6597a8c878a955f93820d"


def ensure(value, why):
    if not value:
        raise ValueError(why)


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, rtol=0.0, atol=tol, equal_nan=False)


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def original_weights():
    """Read two members only, without extracting files or evaluating scores."""
    winner = (
        GCP / "stage4/selected" / DECISION / "mkl_without_effector/winner-state.tar"
    )
    with tarfile.open(checked(winner, FIT_SHA256), "r:") as tar:

        def read(name):
            entry = tar.getmember(name)
            ensure(
                entry.isfile() and entry.size <= 32_000_000, "Unexpected archive member"
            )
            return tar.extractfile(entry).read()

        decision = json.loads(read("decision.json"))
        ensure(
            decision["model"] == "mkl_without_effector", "Historical choice mismatch"
        )
        views = decision["selected_views"]
        with np.load(io.BytesIO(read("kernel_fit.npz")), allow_pickle=False) as values:
            alpha = float(values["alpha"].item())
            weights = dict(zip(views, values["weights"].tolist(), strict=True))
    return {
        "source_sha256": FIT_SHA256,
        "model": decision["model"],
        "penalty": alpha,
        "weights": weights,
    }


def weight_checks(workspace):
    record = json.loads((HERE / "inputs/selected_weights.json").read_bytes())
    if workspace:
        ensure(record == original_weights(), "Selected weights changed")
    w = pd.Series(record["weights"])
    ensure(
        record["penalty"] == 0.2 and record["source_sha256"] == FIT_SHA256,
        "Selected model changed",
    )
    close(w.sum(), 1.0)
    close(
        w[["esmc6b", "genept", "esm3_struct", "ppi_phys", "motif_atac", "attention"]],
        [0.59966672, 0.37448692, 0.02584636, 0.0, 0.0, 0.0],
        5.1e-9,
    )
    dev = csv(GCP / "stage4/artifacts/kernel_weights.csv").query(
        "panel=='a_rescue' and ablation=='without_effector'"
    )
    matrix = dev.pivot(index="outer_fold", columns="kernel", values="weight")
    ensure(
        matrix.shape == (5, 6) and set(matrix) == set(w.index),
        "Missing development coefficients",
    )
    close(matrix.sum(1), np.ones(5))
    close(
        matrix.mean()[["esmc6b", "genept", "esm3_struct"]],
        [0.53033, 0.41751, 0.05216],
        5.1e-6,
    )


def distribution():
    obs = csv(ROOT / "data/processed/cluster_cell_counts.csv").set_index("cluster")
    ensure(
        set(obs.index) == set(range(9))
        and obs.all_cells.sum() == 671453
        and obs.control_cells.sum() == 2000,
        "Original annotation totals differ",
    )
    np.testing.assert_array_equal(obs.all_cells, obs.tf_cells + obs.control_cells)
    close(
        100 * obs.loc[[6, 7, 8], "all_cells"].sum() / obs.all_cells.sum(), 4.29, 0.005
    )
    audit = json.loads((ROOT / "data/processed/data_summary.json").read_bytes())
    ensure(
        audit["source_cells"] == 671453
        and audit["duplicate_cell_ids"] == audit["missing_annotation_cells"] == 0
        and audit["tf_genes_before_filter"] == 1723
        and audit["usable_tf_genes"] == 1086
        and audit["tf_orfs"] == 3264
        and audit["orf_cell_count_max"] == 1000,
        "Changed original QC summary",
    )
    quality = audit["cell_qc"]
    ensure(
        quality["n_genes"]["0.0"] == 700
        and quality["n_genes"]["1.0"] == 5915
        and quality["percent_mito"]["1.0"] < 0.05,
        "Changed QC limits",
    )
    split = csv(SAVED / "gene_splits.csv")
    ensure(
        split.gene.is_unique and sorted(split.split.value_counts()) == [161, 161, 749],
        "Original split changed",
    )
    main = csv(ROOT / "results/model_metrics.csv").set_index("model")
    states = csv(ROOT / "results/per_cluster_metrics.csv")
    selected = csv(ROOT / "results/selected_hyperparameters.csv").set_index("model")
    ensure(
        len(main) == 8
        and len(selected) == 7
        and len(states) == 72
        and states.distribution_test_genes.eq(161).all(),
        "Incomplete original metrics",
    )
    controls = csv(ROOT / "results/batch1_enrichment_ranking_metrics.csv")
    ensure(
        controls.n_test_genes.eq(31).all()
        and len(controls) == 24
        and set(controls.model) == set(main.index),
        "Missing original control summaries",
    )
    for model, group in controls.groupby("model"):
        g = group.sort_values("cluster")
        close(g.cluster, [6, 7, 8])
        close(g.n_enriched, [3, 0, 0])
        ensure(
            g.average_precision.isna().tolist() == [False, True, True],
            "Undefined rescue AP was imputed",
        )
        close(
            g.average_precision.iloc[0],
            main.loc[model, "differentiated_average_precision"],
        )
        ensure(
            g.spearman_log2odds_enrichment.isna().eq(model == "training_mean").all(),
            "Unexpected control correlation",
        )
    for key, g in states.groupby("model"):
        ensure(
            set(g.cluster) == set(range(9)) and len(g) == 9,
            "Per-state summaries missing",
        )
        rare = g[g.cluster >= 6]
        close(
            [g.mae.mean(), rare.mae.mean()],
            main.loc[key, ["mae", "differentiated_mae"]],
        )
        if key == "training_mean":
            ensure(
                np.isnan(main.loc[key, "differentiated_spearman"]),
                "Tied mean has undefined correlation",
            )
        else:
            close(
                rare.pooled_proportion_spearman.mean(),
                main.loc[key, "differentiated_spearman"],
            )
    close(
        100
        * main.loc[["combined_mlp", "training_mean"], ["mae", "differentiated_mae"]],
        [[1.83, 1.13], [1.82, 1.16]],
        0.005,
    )
    close(main.loc[["combined_mlp", "training_mean"], "kl"], [0.0437, 0.0446], 0.00005)
    close(
        main.loc[["combined_mlp", "family_linear"], "differentiated_spearman"],
        [0.163, 0.052],
        0.0005,
    )
    close(
        selected.loc["combined_mlp", ["weight_decay", "best_epoch"]].astype(float),
        [0.01, 8],
    )
    m = states[states.model == "combined_mlp"].set_index("cluster").r2
    ensure(m.idxmax() == 6, "Different best cluster")
    close(m.max(), 0.038, 0.0005)


def panels(workspace):
    # Summaries copied byte-for-byte from the previous release.
    if workspace:
        checked(GCP / "frozen" / DECISION / "heldout_ranking_metrics.csv", HELD_SHA256)
    scores = csv(checked(SAVED / "heldout_ranking_metrics.csv", HELD_SHA256))
    keys = ["family_ridge_b0", "krr_3mod_b0", "primary_ranking"]
    for name, size, hits, valid in [
        ("initial_rescue", 31, 3, 1912),
        ("low_rescue", 59, 1, 1230),
    ]:
        subset = scores[scores.cohort == name].set_index("model").loc[keys]
        ensure(
            len(subset) == 3
            and subset.genes.eq(size).all()
            and subset.hits_endpoint_1.eq(hits).all()
            and subset.AP_valid_vs_family_ridge_b0.eq(valid).all()
            and subset.AP_valid_vs_krr_3mod_b0.eq(valid).all()
            and subset.bootstrap_draws.eq(2000).all()
            and subset.seed.eq(483).all(),
            "Unexpected rescue panel",
        )
        if hits == 1:
            close(subset.top20_hits_endpoint_1, np.zeros(3))
            close(subset.AP.iloc[1:], [1 / 40, 1 / 55])
        else:
            close(subset.AP, [0.587, 0.698, 0.792], 0.0005)
            close(
                subset.iloc[-1][
                    [
                        "AP_low_vs_family_ridge_b0",
                        "AP_high_vs_family_ridge_b0",
                        "AP_low_vs_krr_3mod_b0",
                        "AP_high_vs_krr_3mod_b0",
                    ]
                ].astype(float),
                [-0.133, 0.667, -0.100, 0.500],
                0.0005,
            )
    y = csv(SAVED.parent / "results/yield.csv").set_index("Unnamed: 0")
    close(y.loc[[2, 3], ["Family", "KRR", "MKL"]], [[4 / 3, 1, 2], [2, 2, 2]])
    primary = (
        csv(FINAL / "driver_validation/driver_metrics.csv")
        .query("stage=='historical_test'")
        .set_index("model")
    )
    ensure(
        primary.genes.eq(142).all()
        and primary.c6_hits.eq(2).all()
        and primary.c7_hits.eq(1).all(),
        "Different primary summary",
    )
    close(primary.loc[["krr_3mod", "family_ridge"], "macro_ap"], [0.633, 0.156], 0.0005)
    old = csv(FINAL / "enrichment/test_metrics.csv").query(
        "target=='batch proportions' and feature=='ESM-2'"
    )
    ensure(
        not old.selected.item(), "Exploratory baseline was never the registered choice"
    )
    close(old.AP6.item(), 0.867, 0.0005)
    other = json.loads((FINAL / "external_tfome/external_metrics.json").read_bytes())
    ensure(
        [
            other[k]
            for k in ["matched_to_assay", "ambiguous_excluded", "evaluated", "hits"]
        ]
        == [431, 16, 415, 86],
        "External summary changed",
    )
    close(
        [other["ap"][k] for k in ["three_input_krr", "family_ridge"]],
        [0.215, 0.217],
        0.0005,
    )
    close(other["gene_ci"], [-0.051, 0.058], 0.0005)


def other_comparisons():
    for label, subdir, high in [
        ("legacy", "results", 0.051),
        ("query", "refit/stable", 0.050),
    ]:
        a = csv(SAVED.parent / subdir / "allocation_scores.csv")
        ensure(
            len(a) == 12
            and a.allocation.is_unique
            and a.top6.between(1, 2).all()
            and a.top7.eq(0).all(),
            f"Changed {label} partition results",
        )
        close(a[["AP6", "AP7"]].mean(1), a["mean"])
        close([a["mean"].min(), a["mean"].max()], [0.038, high], 0.0005)
    for tag, n, scores in [
        ("primary", 623, [0.484, 0.469]),
        ("rescue", 138, [0.676, 0.644]),
    ]:
        table = csv(FINAL / f"region_pooling/matched_{tag}_metrics.csv")
        if tag == "primary":
            table = table[table.protocol == "primary_random"].rename(
                columns={"genes": "n", "macro_ap": "ap"}
            )
        ensure(table.n.eq(n).all(), "Region comparison population changed")
        close(table.set_index("model").loc[["whole", "region"], "ap"], scores, 0.0005)
    w2 = csv(FINAL / "continuous/exact_w2_metrics.csv").set_index("model")
    close(
        w2.loc[
            ["Exact-W2 ESM attention", "Exact-W2 TF-blind attention"], "test_W2_squared"
        ],
        [3.30, 3.27],
        0.005,
    )
    profile = csv(FINAL / "review/fine_state_metrics.csv")
    close(
        profile[["TFs", "Mean", "Family", "KRR"]],
        [
            [157, 0.609, 0.611, 0.590],
            [39, 0.693, 0.691, 0.675],
            [12, 0.636, 0.634, 0.633],
            [137, 0.623, 0.625, 0.604],
            [137, 0.621, 0.619, 0.598],
        ],
        0.0005,
    )
    program = csv(
        GCP / "stage1/artifacts/lineage_signatures/seven_program_paired_metrics.csv"
    ).query("model=='hallmark32'")
    ensure(
        len(program) == 35
        and (
            (program.low_vs_family_ridge > 0) & (program.low_vs_three_input_krr > 0)
        ).sum()
        == 1,
        "Program summary changed",
    )


def verify(workspace=False):
    weight_checks(workspace)
    distribution()
    panels(workspace)
    other_comparisons()
    print(
        "Prior aggregate results, shortlist yields, kernel weights and validation summaries verified"
    )
