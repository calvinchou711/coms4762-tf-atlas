"""Replay the development choice and assess its sensitivity to the comparison set.

No freeze, cloud inventory or evaluation function is called. Only previously
computed development scores and the original comparison tables are required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from final_project.gcp_nextgen.dev_benchmarks import resamples
from final_project.gcp_nextgen.model_selection import BASELINES, select_models
from final_project.rebuilt_paper.analysis.ap_metrics import ci, weighted_ap, weights
from .cohort import FINAL, GCP, HERE, checked, identities, save, save_json

MKL = "mkl_without_effector"
STAGE4 = "stage4/artifacts/development_oof.csv.gz"
FILES = {
    STAGE4: "09882d2fff92bbcae6eccbd323ada91fac72ec3b006a45a4c64438e6e4f2dab7",
    "stage2/mechanistic_oof.csv.gz": "96171170e16c0db448bbfe00ce6ddc6aca2b59f6992779401c9a18889c030935",
    "effector_intrinsic_oof.csv.gz": "851d4b5fa38f6565a3c6aed9b639c9c882e833c951f48130c54a9f4f3848a2dc",
    "effector_deep_oof.csv.gz": "78be8a70b8a98e86a16b05e3261b2967f042e60affc3a700283df3abdf45972a",
    "stage1/artifacts/hallmark/oof.csv.gz": "bdb3f7079798b6c7c3e605092a6de9f31458491aeba554353dc224f86c77fedc",
}


def development_receipt():
    """Use a pinned relative-path projection of the write-once historical decision."""
    receipt = json.loads(checked(HERE / "inputs/development_receipt.json",
                                 "b896a61e027b8bb08cfcb028b67007b60d72cf867a215d0215213367dcf75708").read_bytes())
    original = GCP / "milestone4_selection.json"
    if original.exists():
        raw = json.loads(checked(original,
                                 "117e3b47a7f6d81fd492cde78007df381714eb8b10ae74e125680ff3edc69ec5").read_bytes())
        inputs = raw["development_inputs"]
        raw["development_inputs"] = {k.split("/gcp_nextgen/")[1]: v for k, v in inputs.items()}
        if len(raw["development_inputs"]) != len(inputs) or receipt != {k: raw[k] for k in receipt}:
            raise ValueError("Portable receipt diverges from the original selection")
    return receipt


def replay():
    """Use explicit relative names. Ignore historical absolute host prefixes."""
    receipt = development_receipt()
    checked(GCP / "selection_protocol.json", receipt["selection_protocol_sha256"])
    sources = {}
    for path, digest in receipt["development_inputs"].items():
        rel = path.rsplit("/gcp_nextgen/", 1)[-1]
        candidate = (GCP / rel).resolve()
        if not candidate.is_relative_to(GCP) or rel in sources:
            raise ValueError("Ambiguous development source")
        sources[rel] = checked(candidate, digest)
    ranking = [sources[k] for k in ("stage1/artifacts/milestone1_gate_metrics.csv",
                                   "stage4/artifacts/development_metrics.csv")]
    validation = []
    for model in ("cellflow", "state"):
        record, = [p for name, p in sources.items()
                   if name.endswith(f"/report/{model}/paired_validation_intervals.csv")]
        validation.append(record)
    now, scores = select_models(ranking, validation)
    if now["selection"] != receipt["selection"]:
        raise ValueError("Decision changed")
    archived = pd.read_csv(checked(GCP / "selection_development_metrics.csv",
                                   receipt["gate_table_sha256"]), float_precision="round_trip")
    # Column types may vary across pandas releases. Ignore only representation differences.
    pd.testing.assert_frame_equal(scores, archived, rtol=1e-14, atol=1e-15, check_dtype=False)
    passing = scores[scores.benchmark.isin(["a_primary", "a_rescue", "a_shared_ng"])
                     & (scores.AP_low_vs_family_ridge_b0 > 0)
                     & (scores.AP_low_vs_krr_3mod_b0 > 0)]
    return {"selection": now["selection"], "rows": len(scores), "columns": len(scores.columns),
            "source_hashes": len(sources), "numeric_match": True,
            "passed_both": passing[["benchmark", "model", "AP", "AP_low_vs_family_ridge_b0",
                                    "AP_low_vs_krr_3mod_b0"]].to_dict("records")}, archived


def rescue():
    genes, _, manifest = identities("rescue")
    path = checked(FINAL / "driver_validation/batch_transfer_oof_predictions.csv",
                   "9c3708d4e93eb109721d89a9d5d31bb881c68b29d432ff1fb933a77b5fa1bb87")
    frame = pd.read_csv(path, float_precision="round_trip").set_index("gene").sort_index()
    np.testing.assert_array_equal(frame.index, genes)
    stages = {}
    for name, digest in FILES.items():
        table = pd.read_csv(checked(GCP / name, digest), float_precision="round_trip")
        z = table[table.benchmark == "a_rescue"]
        for model, rows in z.groupby("model"):
            rows = rows.sort_values("gene")
            np.testing.assert_array_equal(rows.gene, genes)
            np.testing.assert_array_equal(rows.fold, frame.fold)
            if model in frame or len(rows) != len(genes):
                raise ValueError("Duplicate rescue scores")
            frame[model] = rows.pred6.to_numpy()
            stages[model] = name
    later = sorted(k for k, v in stages.items() if v == STAGE4)
    if (len(genes), len(later), len(stages)) != (163, 22, 27):
        raise ValueError("Incomplete rescue panel")
    families = np.array([";".join(manifest["dbd_families"][g]) or "Unknown" for g in genes])
    return frame, families, later, sorted(stages)


def simultaneous(point, delta):
    """Max absolute centered deviation scaled by each contrast's bootstrap SD.

    A descriptive sensitivity calculation, conditional on these particular fits
    and models. This is not a permutation null or a post-selection guarantee.
    """
    if delta.ndim != 2 or len(delta) != len(point) or not np.isfinite(delta).all():
        raise ValueError("Invalid contrast matrix")
    sd = np.std(delta, axis=1, ddof=1)
    if np.any(sd <= 0):
        raise ValueError("A constant contrast cannot be standardized")
    maximum = np.max(np.abs((delta - point[:, None]) / sd[:, None]), axis=0)
    critical = np.quantile(maximum, 0.95)
    return sd, critical, point - critical * sd, point + critical * sd


def intervals(frame, families, later, models, archived):
    names = [*BASELINES, *models]
    y = frame.c6_hit.to_numpy()
    points = np.array([average_precision_score(y, frame[name]) for name in names])
    resolved = np.array([("single_" + g if f == "Unknown" or ";" in f else f)
                         for g, f in zip(frame.index, families)])
    rows = []
    for unit, blocks in [("gene", frame.index), ("resolved_plus_singletons", resolved),
                         ("literal_label_including_unknown", families)]:
        w = weights(blocks, integer=True)
        n = w @ y
        w = w[(n > 0) & (n < w.sum(1))]
        if unit == "gene":
            np.testing.assert_array_equal(w, resamples(y[:, None], mode="rescue"))
        boot = np.array([weighted_ap(y, frame[m], w) for m in names])
        for compare in (later, models):
            ix = np.array([names.index(m) for m in compare])
            for j, ref in enumerate(BASELINES):
                point = points[ix] - points[j]
                delta = boot[ix] - boot[j]
                sd, critical, lower, upper = simultaneous(point, delta)
                for i, model in enumerate(compare):
                    lo, hi = ci(delta[i])
                    if unit == "gene":
                        record = archived.loc[model]
                        np.testing.assert_allclose([points[ix[i]], point[i], lo, hi],
                                                   [record.AP, record[f"AP_gain_vs_{ref}"],
                                                    record[f"AP_low_vs_{ref}"], record[f"AP_high_vs_{ref}"]],
                                                   atol=1e-12, rtol=0, err_msg=f"{model} versus {ref}")
                    rows.append(dict(unit=unit, blocks=len(set(blocks)), valid=len(w),
                                     candidates=len(compare), model=model, reference=ref,
                                     AP=points[ix[i]], gain=point[i], low=lo, high=hi,
                                     sd=sd[i], critical=critical, simultaneous_low=lower[i],
                                     simultaneous_high=upper[i]))
    return pd.DataFrame(rows)


def influence(frame, families):
    """Drop observations when scoring only. No model is refitted."""
    y = frame.c6_hit.to_numpy()
    rows = []
    for excluded in [(), *[(f,) for f in sorted(set(families[y == 1]))], ("bHLH", "Homeodomain")]:
        keep = ~np.isin(families, excluded)
        if len(np.unique(y[keep])) != 2:
            raise ValueError("No two-class sensitivity after exclusion")
        points = {key: average_precision_score(y[keep], frame[key].to_numpy()[keep])
                  for key in (*BASELINES, MKL)}
        rows.append(dict(excluded=" + ".join(excluded) or "none", genes=keep.sum(),
                         hits=y[keep].sum(), **points))
    return pd.DataFrame(rows)


def main(out):
    audit, scores = replay()
    frame, families, later, models = rescue()
    archived = scores[scores.benchmark == "a_rescue"].set_index("model")
    table = intervals(frame, families, later, models, archived)
    leave = influence(frame, families)
    save_json(audit, out, "selection_replay.json")
    save(table, out, "rescue_intervals.csv")
    save(leave, out, "rescue_influence.csv")
    print(audit)
    print(table[table.model == MKL].round(5).to_string(index=False))
    print(leave.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    main(parser.parse_args().output)
