"""Compare out-of-fold rescue development predictions for fine states within cluster 6."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


BASELINES = {
    "mean": "Training mean",
    "family": "Family ridge",
    "krr": "KRR, original grid",
    "krr_wide": "KRR, wider penalty grid",
}
CANDIDATES = {
    "esmc6b": "ESM-C 6B",
    "esm3_struct": "ESM3 structure and function",
    "genept": "GenePT",
    "mkl": "Multiple-kernel learning",
    "mlp": "Neural network (zero epochs allowed)",
    "mlp_trained": "Neural network (trained only)",
}
METHODS = {**BASELINES, **CANDIDATES}


def outcomes(project):
    """Use the same state labels, TF order and eligibility rules as fine_state_prediction."""
    data = pd.read_parquet(
        project / "gcp_nextgen/stage1/artifacts/state_groups.parquet"
    )
    data = data.loc[~data.gene.isin(["GFP", "mCherry"])]
    total = data.groupby(["batch", "gene"]).cells.sum()
    cells = (
        data.loc[data.louvain.eq("6")]
        .pivot_table(
            index=["batch", "gene"],
            columns="difflouvain",
            values="cells",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(total.index, fill_value=0)
    )
    rescue = cells.loc["1"].sort_index()
    if rescue.shape != (163, 25) or len(cells.loc["0"]) != 821:
        raise ValueError(
            "Expected 821 primary and 163 rescue development TFs with 25 states"
        )
    depth = rescue.sum(axis=1)
    primary_fraction = cells.loc["0"].sum(axis=1) / total.loc["0"]
    subsets = {
        "defined": depth[depth > 0].index,
        "rescue_20_plus": depth[depth >= 20].index,
        "primary_10pct": rescue.index.intersection(
            primary_fraction[primary_fraction >= 0.10].index
        ),
    }
    if [len(s) for s in subsets.values()] != [157, 39, 12] or (
        depth[subsets["primary_10pct"]] == 0
    ).any():
        raise ValueError(
            "Unexpected development subset membership or missing strong response"
        )
    return rescue.div(depth.replace(0, np.nan), axis=0), subsets


def predictions(project, directory, truth):
    """Align both axes by name and require each method to use identical outer folds."""
    review = project / "review"
    ordinary = pd.read_csv(review / "fine_state_predictions.csv.gz").query(
        "design == 'a_rescue'"
    )
    saved = {
        name: ordinary.loc[ordinary.model.eq(label)]
        for name, label in [("mean", "Mean"), ("family", "Family"), ("krr", "KRR")]
    }
    saved["krr_wide"] = pd.read_csv(review / "fine_state_penalty_check.csv.gz")
    genes, states = truth.index, truth.columns
    matrices = {}
    for name, frame in saved.items():
        table = frame.set_index("gene", verify_integrity=True).sort_index()
        if not table.index.equals(genes):
            raise ValueError(f"Expected all rescue development TFs in {name}")
        if name == "mean":
            folds = table.fold.to_numpy()
            if set(folds) != set(range(5)):
                raise ValueError("Expected five ordinary development folds")
        elif not np.array_equal(folds, table.fold.to_numpy()):
            raise ValueError(f"Unexpected fold assignment in {name}")
        matrices[name] = table[states].to_numpy(float)

    with np.load(directory / "predictions.npz", allow_pickle=False) as new:
        row = pd.Index(new["genes"]).get_indexer(genes)
        col = pd.Index(new["states"]).get_indexer(states)
        if (len(new["genes"]), len(new["states"])) != truth.shape or min(
            row.min(), col.min()
        ) < 0:
            raise ValueError(
                "Prediction labels must match all 163 development TFs and 25 states"
            )
        if new["fold"].shape != folds.shape or not np.array_equal(
            new["fold"][row], folds
        ):
            raise ValueError(
                "New predictions do not use the same outer folds as saved baselines"
            )
        for name in CANDIDATES:
            raw = new[name]
            if raw.shape != truth.shape:
                raise ValueError(f"Expected {truth.shape} probabilities for {name}")
            matrices[name] = raw[np.ix_(row, col)].astype(float)

    for name, matrix in matrices.items():
        if (
            not np.isfinite(matrix).all()
            or (matrix < 0).any()
            or not np.allclose(matrix.sum(axis=1), 1, atol=1e-6, rtol=0)
        ):
            raise ValueError(f"Invalid probability vectors for {name}")
    return matrices


def summarize(truth, matrices, subsets):
    # Preserve undefined outcomes as NaN, including for the training-mean baseline.
    scores = pd.DataFrame(
        {
            name: np.sqrt(truth.to_numpy() * matrix).sum(axis=1)
            for name, matrix in matrices.items()
        },
        index=truth.index,
    )
    rows = []
    for subset, genes in subsets.items():
        table = scores.loc[genes]
        if table.isna().any().any():
            raise ValueError(f"Missing scores in {subset}")
        n = len(genes)
        # Reproduce the notebook's paired percentile bootstrap on sorted TF names.
        draws = np.random.default_rng(483).multinomial(n, np.full(n, 1 / n), size=2000)
        for name in METHODS:
            row = dict(
                subset=subset, n_tfs=n, model=name, mean_affinity=table[name].mean()
            )
            for baseline in BASELINES:
                gap = (table[name] - table[baseline]).to_numpy()
                low, high = np.quantile(draws @ gap / n, [0.025, 0.975])
                row[f"delta_vs_{baseline}"] = gap.mean()
                row[f"low_vs_{baseline}"] = low
                row[f"high_vs_{baseline}"] = high
            rows.append(row)
    return pd.DataFrame(rows)


def difference(row, ref):
    if row.name == ref:
        return "—"
    values = [row[f"{field}_vs_{ref}"] for field in ("delta", "low", "high")]
    estimate, low, high = (
        f"{v:+.5f}" if abs(v) >= 0.000005 else "0.00000" for v in values
    )
    return f"{estimate} [{low}, {high}]"


def markdown(summary, models):
    all_tf = summary.loc[summary.subset.eq("defined")].set_index("model")
    by_group = summary.pivot(index="model", columns="subset", values="mean_affinity")
    new = all_tf.loc[[name for name in CANDIDATES if name != "mlp_trained"]]
    ref_score = all_tf.loc[["family", "krr_wide"], "mean_affinity"].max()
    ahead = int((new.mean_affinity.round(5) > np.round(ref_score, 5)).sum())
    count = ["None", "One", "Two", "Three", "Four", "All"][ahead]
    epochs = [fold["mlp"]["epochs"] for fold in models]
    forced = [fold["mlp_trained"]["epochs"] for fold in models]
    if all(epoch == 0 for epoch in epochs):
        stopping = (
            "In every fold, validation favored stopping before the first training update. "
            "That choice gives every TF in the fold the same average training profile."
        )
    else:
        stopping = f"Validation selected {', '.join(map(str, epochs))} epochs across the five folds."
    if len(set(forced)) == 1:
        trained = f"When we required training, validation selected {forced[0]} epochs in every fold."
    else:
        trained = f"When we required training, validation selected {', '.join(map(str, forced))} epochs."
    lines = [
        "# Predicting the mix of cell states within cluster 6",
        "",
        "How closely can a model trained on other transcription factors (TFs) predict which "
        "of 25 subgroups a TF’s cluster 6 cells occupy? We trained on the primary screen "
        "and evaluated the same five groups of follow-up TFs as in Appendix H. Each TF was "
        "excluded from its own training and tuning data. All 163 TFs received predictions. "
        "Six had no cluster 6 cells, leaving 157 observed profiles to score.",
        "",
        f"{count} of the five additional models scored higher on average than both family ridge "
        "and kernel ridge regression (KRR) with the wider penalty grid. "
        "These are exploratory comparisons on development data.",
        "",
        f"**What did the neural network learn?** {stopping} {trained} "
        "The trained-only row reports this separate sensitivity check.",
        "",
        "## Average similarity and paired differences",
        "",
        "Bhattacharyya affinity ranges from 0 for disjoint profiles to 1 for identical profiles. "
        "Each TF contributes equally. Positive differences favor the model in that row.",
        "",
        "| Model | Affinity | Difference vs family ridge [95% interval] | Difference vs wider KRR [95% interval] |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, label in METHODS.items():
        r = all_tf.loc[name]
        lines.append(
            f"| {label} | {r.mean_affinity:.5f} | {difference(r, 'family')} | {difference(r, 'krr_wide')} |"
        )
    lines.extend(
        [
            "",
            "## Sensitivity to which TFs we score",
            "",
            "The first subset has more cells per rescue profile. The second includes TFs "
            "with at least 10% of primary cells in cluster 6. These subsets can overlap. "
            "We used the same predictions throughout.",
            "",
            "| Model | ≥20 rescue cluster 6 cells (39 TFs) | Strong primary response (12 TFs) |",
            "| --- | ---: | ---: |",
        ]
    )
    for name, label in METHODS.items():
        r = by_group.loc[name]
        lines.append(f"| {label} | {r.rescue_20_plus:.5f} | {r.primary_10pct:.5f} |")
    lines.extend(
        [
            "",
            "The [full table](summary.csv) gives paired differences against all four baselines. "
            "Intervals use the central 95% of 2,000 resamples of TFs with replacement (seed 483), "
            "keeping predictions paired and fits fixed. They do not capture variation from "
            "refitting, dependence among related TFs or selection across models. The small "
            "subsets are descriptive.",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Project root containing final_project"
    )
    parser.add_argument(
        "--dir", type=Path, required=True, help="Directory containing predictions.npz"
    )
    args = parser.parse_args()
    project = (
        args.root / "final_project"
        if (args.root / "final_project").is_dir()
        else args.root
    )
    truth, subsets = outcomes(project)
    matrices = predictions(project, args.dir, truth)
    summary = summarize(truth, matrices, subsets)
    models = json.loads((args.dir / "fit.json").read_text())["models"]
    report = markdown(summary, models)
    summary.to_csv(args.dir / "summary.csv", index=False)
    (args.dir / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
