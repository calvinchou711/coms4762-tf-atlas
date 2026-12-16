"""Course copy of the shared numerical definitions from final_project/gcp_nextgen/freeze.py."""
# Full source SHA-256 d442096bb793f029b8433abe781f91ccff3adac33b03a1d3648ac695a54abff6
import numpy as np


BASELINES = ("family_ridge_b0", "krr_3mod_b0")


PANELS = {
    "primary": "a_primary",
    "distribution": "distribution_validation",
    "initial_rescue": "a_rescue",
    "low_rescue": "a_rescue",
    "external_ng": "a_shared_ng",
}


def complete_paired_draws(row, benchmark, metric):
    if metric == "rho":
        # Tied predictions may yield an undefined Spearman draw even when AP exists.
        return all(row.get(f"rho_valid_vs_{ref}") == 2000 for ref in BASELINES)
    if metric == "W2":
        return row.get("valid_W2_draws") == 2000
    required = 1997 if benchmark == "a_primary" else 2000
    return row.get("valid_AP_draws") == required


def qualifying(metrics, benchmark, model, metric="AP"):
    s = metrics.loc[metrics.benchmark.eq(benchmark) & metrics.model.eq(model)]
    if len(s) != 1 or model in BASELINES:
        raise ValueError("Ambiguous candidate or development panel")
    row = s.iloc[0]
    # The archived primary analysis has three draws with no hits at one endpoint.
    if not complete_paired_draws(row, benchmark, metric):
        raise ValueError("Incomplete paired bootstrap")
    lows = {r: float(row[f"{metric}_low_vs_{r}"]) for r in BASELINES}
    if not all(np.isfinite(x) and x > 0 for x in lows.values()):
        raise ValueError("The paired development gate did not clear both baselines")
    return lows
