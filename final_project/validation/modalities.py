"""Describe the proposal's paired comparisons on already saved development fits.

All contrasts were specified after viewing the corresponding summaries. We
report every pair of input choices for each architecture and each neural versus
linear contrast with the same inputs. There is no selection or retraining.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from final_project.rebuilt_paper.analysis.ap_metrics import weighted_ap, weights
from .cohort import RESULTS, load, save
from .distribution import METRICS, PRED, family_weights, losses
from .ranking import score


def pairs():
    inputs = ("combined", "genept", "esm2")
    for arch in ("mlp", "linear"):
        for a, b in combinations(inputs, 2):
            yield f"{a}_{arch}", f"{b}_{arch}"
    for name in inputs:
        yield name + "_mlp", name + "_linear"


def compare(data, forecasts, metrics, precision):
    """Compute each paired gain from matched per-gene forecasts, fold by fold."""
    models = sorted(set(m for pair in pairs() for m in pair))
    w = family_weights(data.families)
    primary = data.primary[:, 6:8] / data.primary.sum(1)[:, None]
    hits = primary >= 0.10
    wa = weights(data.families, seed=709)
    n = wa @ hits
    wa = wa[((n > 0) & (n < wa.sum(1, keepdims=True))).all(1)]
    if len(wa) != 1910 or len(w) != 2000:
        raise ValueError("Unexpected valid family draws")
    rows = []
    for outcome in ("primary", "pooled"):
        y = getattr(data, outcome)
        y = y / y.sum(1, keepdims=True)
        for protocol, repeats in [
            ("matched_random", range(3)),
            ("family_disjoint", range(1)),
        ]:
            subset = forecasts[
                (forecasts.screen == outcome) & (forecasts.protocol == protocol)
            ]
            estimates = {}
            for m in models:
                g = subset[subset.model == m]
                if len(g) != len(repeats) * len(y):
                    raise ValueError("Incomplete matched distribution outputs")
                by_repeat, ap, draws = [], [], []
                for r in repeats:
                    f = g[g.repeat == r].sort_values("gene")
                    np.testing.assert_array_equal(f.gene, data.genes)
                    np.testing.assert_array_equal(f.fold, data.folds[protocol, r])
                    pred = f[PRED].to_numpy()
                    loss = losses(y, pred)
                    ref = metrics.loc[(outcome, protocol, m, str(r)), METRICS]
                    np.testing.assert_allclose(loss.mean(0), ref, atol=1e-12, rtol=0)
                    by_repeat.append(loss)
                    if outcome == "primary":
                        point = score(primary, pred[:, 6:8])["macro_ap"]
                        np.testing.assert_allclose(
                            point,
                            precision.loc[(protocol, m, r), "macro_ap"],
                            rtol=0,
                            atol=1e-12,
                        )
                        ap.append(point)
                        draws.append(
                            np.mean(
                                [
                                    weighted_ap(hits[:, j], pred[:, j + 6], wa)
                                    for j in [0, 1]
                                ],
                                0,
                            )
                        )
                avg = np.mean(by_repeat, 0)
                estimates[m] = {
                    key: (avg[:, j].mean(), w @ avg[:, j], -1)
                    for j, key in enumerate(METRICS)
                }
                if outcome == "primary":
                    estimates[m]["macro_ap"] = (np.mean(ap), np.mean(draws, 0), 1)
            for a, b in pairs():
                for key, (value, draw, sign) in estimates[a].items():
                    ref, other, _ = estimates[b][key]
                    delta = sign * (draw - other)
                    if not np.isfinite(delta).all():
                        raise ValueError("Undefined paired contrast")
                    lo, hi = np.quantile(delta, [0.025, 0.975])
                    rows.append(
                        dict(
                            screen=outcome,
                            protocol=protocol,
                            model=a,
                            reference=b,
                            metric=key,
                            estimate=value,
                            baseline=ref,
                            gain=sign * (value - ref),
                            lower=lo,
                            upper=hi,
                            valid=len(delta),
                        )
                    )
    return pd.DataFrame(rows)


def run(directory, out):
    def read(name):
        return pd.read_csv(directory / name, float_precision="round_trip")

    forecasts = read("distribution_predictions.csv.gz")
    metrics = read("distribution_metrics.csv").set_index(
        ["screen", "protocol", "model", "repeat"], verify_integrity=True
    )
    ap = (
        read("bridge.csv")
        .query("pooling=='raw'")
        .set_index(["protocol", "model", "repeat"], verify_integrity=True)
    )
    result = compare(load(), forecasts, metrics, ap)
    save(result, out, "paired_modalities.csv")
    print(
        result.query(
            "model=='combined_mlp' and (metric=='macro_ap' or (screen=='pooled' and metric!='kl'))"
        )
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=RESULTS)
    p.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    a = p.parse_args()
    with threadpool_limits(limits=1):
        run(a.input, a.output)
