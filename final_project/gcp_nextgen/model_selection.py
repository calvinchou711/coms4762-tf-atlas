"""Select at most two models from paired development results before any outcome release."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .freeze import BASELINES, PANELS, complete_paired_draws, qualifying


def distribution_gate_table(paths):
    """Express exact transport improvement as baseline loss minus candidate loss."""
    rows = []
    control_map = {"family_ridge": BASELINES[0], "three_input_krr": BASELINES[1]}
    for path in paths:
        data = pd.read_csv(path, float_precision="round_trip")
        exact = data.loc[
            data.metric.eq("exact_W2_squared") & data.baseline.isin(control_map)
        ]
        if len(exact) != 2 or set(exact.baseline) != set(control_map):
            raise ValueError("Missing paired distribution control")
        if (
            exact.candidate.nunique() != 1
            or exact.candidate_point.nunique() != 1
            or not exact.genes.eq(161).all()
            or not exact.seed.eq(483).all()
            or not exact.bootstrap_draws.eq(2000).all()
            or not exact.finite_paired_draws.eq(2000).all()
        ):
            raise ValueError(
                "Distribution gate requires the complete registered validation comparison"
            )
        row = {
            "model": exact.iloc[0].candidate,
            "benchmark": "distribution_validation",
            "exact_W2_squared": exact.iloc[0].candidate_point,
            "valid_W2_draws": 2000,
        }
        for record in exact.itertuples():
            ref = control_map[record.baseline]
            row["W2_gain_vs_" + ref] = -record.candidate_minus_baseline
            row["W2_low_vs_" + ref] = -record.ci975
            row["W2_high_vs_" + ref] = -record.ci025
        rows.append(row)
    return pd.DataFrame(rows)


def select_models(ranking_files, distribution_files):
    """Return a deterministic cross-panel choice and every eligible prediction roster."""
    ranking = pd.concat([pd.read_csv(p, float_precision="round_trip") for p in ranking_files], ignore_index=True)
    if (
        not ranking.requested_bootstrap_draws.eq(2000).all()
        or not ranking.bootstrap_seed.eq(483).all()
    ):
        raise ValueError("Unexpected ranking resampling design")
    ranking = ranking.loc[~ranking.model.isin(BASELINES)]
    dist = distribution_gate_table(distribution_files)
    all_scores = pd.concat([ranking, dist], ignore_index=True)
    if all_scores.duplicated(["model", "benchmark"]).any():
        raise ValueError("Ambiguous duplicate development model ID and benchmark")
    slots = {
        "primary_ranking": (
            ("a_primary", "AP", "AP", 1),
            ("a_rescue", "AP", "AP", 1),
            ("a_shared_ng", "AP", "AP", 1),
        ),
        "continuous": (
            ("a_shared_ng", "rho", "spearman", 1),
            ("distribution_validation", "W2", "exact_W2_squared", -1),
        ),
    }
    chosen = {}
    for slot, priorities in slots.items():
        for panel, metric, point_column, sign in priorities:
            candidates = all_scores.loc[all_scores.benchmark.eq(panel)]
            winners = []
            for row in candidates.to_dict("records"):
                if not np.isfinite(row[point_column]):
                    if metric == "rho" and pd.isna(row[point_column]):
                        # Constant predictions have undefined Spearman correlation.
                        continue
                    raise ValueError("Nonfinite primary development estimate")
                lowers = [row[f"{metric}_low_vs_{base}"] for base in BASELINES]
                if not all(np.isfinite(v) and v > 0 for v in lowers):
                    continue
                if metric == "rho" and not complete_paired_draws(row, panel, metric):
                    continue
                qualifying(all_scores, panel, row["model"], metric)
                winners.append((-sign * row[point_column], -min(lowers), row["model"]))
            if not winners:
                continue
            model = min(winners)[2]
            eligible = []
            for cohort, corresponding in PANELS.items():
                applicable = (
                    slot == "primary_ranking"
                    and corresponding != "distribution_validation"
                    or slot == "continuous"
                    and corresponding == panel
                )
                if not applicable:
                    continue
                record = all_scores.loc[
                    all_scores.model.eq(model) & all_scores.benchmark.eq(corresponding)
                ]
                if not record.empty and all(
                    record.iloc[0][f"{metric}_low_vs_{base}"] > 0 for base in BASELINES
                ):
                    qualifying(all_scores, corresponding, model, metric)
                    eligible.append(cohort)
            chosen[slot] = {
                "model": model,
                "metric": metric,
                "selection_panel": panel,
                "eligible_cohorts": sorted(eligible),
            }
            break
    files = list(ranking_files) + list(distribution_files)
    receipt = {
        "selection": chosen,
        "development_inputs": {
            str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in files
        },
    }
    return receipt, all_scores
