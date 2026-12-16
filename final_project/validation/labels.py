"""Check the effect of adjustment scope and depth on existing development results.

See LABEL_CHECKS.md. No queries from a historical test set are admitted.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, hypergeom
from threadpoolctl import threadpool_limits

from analysis.train_models import enrichment
from .cohort import ROOT, RESULTS, CLUSTERS, checked, counts, identities, save
from .selection import rescue
from .transfer import MODELS


def adjusted(p, eligible):
    """Adjust exactly the three endpoints supplied for these observations."""
    p, eligible = np.asarray(p, float), np.asarray(eligible)
    if (
        p.shape != eligible.shape
        or p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or eligible.dtype.kind != "b"
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p > 1).any()
    ):
        raise ValueError("Invalid panel of Fisher tests or effect indicators")
    q = false_discovery_control(p, axis=None).reshape(p.shape)
    return (eligible & (q < 0.05)).astype(int), q


def panel_data():
    genes, quarantine, _ = identities("rescue")
    pooled, primary = counts(genes, quarantine)
    r = pooled - primary
    n = r.sum(1, keepdims=True)
    path = checked(
        ROOT / "data/processed/control_cluster_counts.csv",
        "a1ac3dfe6984abc6ba971dba48305897034644e4295e567544c7d30fdcc32d6b",
    )
    ctrl = pd.read_csv(path, index_col=0)[CLUSTERS].sum().to_numpy()
    if (
        len(genes) != 163
        or (n < 20).any()
        or (pooled.sum(1) < 50).any()
        or ctrl.sum() != 2000
    ):
        raise ValueError("Ineligible counts for development comparison")
    # One independent test per cell-count table. Multiplicity adjustment is separate.
    a, b = r[:, 6:], ctrl[6:]
    p = hypergeom.sf(a - 1, n + ctrl.sum(), a + b, n)
    odds = (a + 0.5) * (ctrl.sum() - b + 0.5) / ((n - a + 0.5) * (b + 0.5))
    old_odds, old_calls, old_p, old_q = enrichment(r, ctrl, [6, 7, 8])
    calls, q = adjusted(p, odds >= 2)
    np.testing.assert_allclose(np.log2(odds), old_odds[:, 6:], rtol=0, atol=1e-12)
    np.testing.assert_allclose(p, old_p[:, 6:], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(q, old_q[:, 6:], rtol=1e-12, atol=1e-15)
    np.testing.assert_array_equal(calls, old_calls[:, 6:])
    original = rescue()[0].c6_hit
    np.testing.assert_array_equal(original.index, genes)
    return pd.Index(genes), p, odds >= 2, original, pd.Series(n[:, 0], index=genes)


def read_panel(directory, original, depth):
    def read(name):
        return pd.read_csv(directory / name, float_precision="round_trip")

    scores = read("transfer_scores.csv.gz").query("pooling=='raw'").copy()
    splits = read("transfer_splits.csv.gz")
    a, b = [scores[scores.panel == name] for name in ("a_rescue", "b_rescue")]
    if (
        len(a) != 163
        or len(b) != 141
        or len(scores) != 304
        or set(a.gene) != set(original.index)
        or not set(b.gene) < set(a.gene)
        or scores.duplicated(["panel", "gene"]).any()
        or splits.duplicated(["panel", "fold", "gene"]).any()
        or set(splits.gene) != set(a.gene)
        or not np.isfinite(scores[list(MODELS)]).all().all()
    ):
        raise ValueError("Unexpected transfer scores or training roles")
    np.testing.assert_array_equal(scores.hit, original.loc[scores.gene])
    scores["depth"] = depth.loc[scores.gene].to_numpy()
    return scores, splits


def check_roles(data, scores, splits, pilot=False):
    names, p, eligible, original, _ = data
    rows = []

    def assess(panel, genes, scope, fold=-1, inner=-1):
        j = names.get_indexer(genes)
        if len(j) != len(set(j)) or (j < 0).any():
            raise ValueError("Unknown or duplicated response")
        y = adjusted(p[j], eligible[j])[0][:, 0]
        old = original.loc[genes].to_numpy()
        rows.append(
            dict(
                panel=panel,
                scope=scope,
                fold=fold,
                inner=inner,
                genes=len(j),
                tests=3 * len(j),
                prior=int(old.sum()),
                new=int(y.sum()),
                gained=int((y > old).sum()),
                lost=int((y < old).sum()),
            )
        )

    for panel, z in scores.groupby("panel"):
        fam = z.set_index("gene").family
        if set(z.fold) != set(range(5)):
            raise ValueError("Incomplete outer folds")
        assess(panel, z.gene, "development")
        for fold, queries in z.groupby("fold"):
            tr = splits[(splits.fold == fold) & (splits.panel == panel)]
            if set(tr.gene) != set(z.gene) - set(queries.gene) or (
                panel == "b_rescue" and set(fam.loc[tr.gene]) & set(queries.family)
            ):
                raise ValueError("Training and query roles disagree")
            assess(panel, tr.gene, "outer", fold)
            for inner, validation in tr.groupby("inner"):
                fit = tr[tr.inner != inner].gene
                if panel == "b_rescue" and set(fam.loc[fit]) & set(
                    fam.loc[validation.gene]
                ):
                    raise ValueError("Inner family overlap")
                assess(panel, fit, "inner", fold, inner)
            if pilot:
                break
    return pd.DataFrame(rows)


def matched_order(scores):
    """Compare only scores from a common fit. A repeated nonhit gets no extra vote within a hit."""
    a = scores[scores.panel == "a_rescue"]
    fields = [*MODELS, "depth"]
    if (
        not a.gene.is_unique
        or (a.depth < 20).any()
        or set(a.hit) != {0, 1}
        or not np.isfinite(a[fields]).all().all()
    ):
        raise ValueError("Invalid depth or scores")
    pairs = a[a.hit == 1].merge(a[a.hit == 0], on="fold", suffixes=("_hit", "_other"))
    ratio = pairs.depth_hit / pairs.depth_other
    ratio = np.maximum(ratio, 1 / ratio)
    common = set(pairs.loc[ratio <= 1.25, "gene_hit"])
    if not common:
        raise ValueError("No overlapping depths")
    results = []
    for label, mask in (
        ("all", np.ones(len(pairs), bool)),
        ("twice", ratio <= 2),
        ("within_25pct", ratio <= 1.25),
    ):
        for scope in ("eligible", "common"):
            z = pairs[mask & ((scope == "eligible") | pairs.gene_hit.isin(common))]
            for model in fields:
                pos, neg = z[model + "_hit"], z[model + "_other"]
                win = (pos > neg).astype(float) + 0.5 * (pos == neg)
                per_hit = win.groupby(z.gene_hit).mean()
                by_family = per_hit.groupby(a.set_index("gene").family).mean()
                if not np.isfinite(per_hit).all() or (
                    scope == "common" and set(per_hit.index) != common
                ):
                    raise ValueError("Inconsistent depth comparison")
                results.append(
                    dict(
                        maximum_ratio=label,
                        scope=scope,
                        model=model,
                        pairs=len(z),
                        hits=len(per_hit),
                        families=len(by_family),
                        nonhits=z.gene_other.nunique(),
                        ties=int((pos == neg).sum()),
                        concordance=per_hit.mean(),
                        family_mean=by_family.mean(),
                    )
                )
    return pd.DataFrame(results)


def sign_counts(diff):
    """Enumerate a descriptive sign symmetry reference, including all ties."""
    diff = np.asarray(diff, float)
    if (
        diff.ndim != 1
        or len(diff) < 2
        or len(diff) > 12
        or not np.isfinite(diff).all()
        or np.any(abs(diff) > 1)
    ):
        raise ValueError("Expected two to twelve paired family concordances")
    diff = np.where(np.abs(diff) < 1e-12, 0, diff)
    n = len(diff)
    signed = np.array(list(product([-1, 1], repeat=n))) @ diff / n
    loo = (diff.sum() - diff) / (n - 1)
    return dict(
        families=n,
        positive=int((diff > 0).sum()),
        zero=int((diff == 0).sum()),
        negative=int((diff < 0).sum()),
        gain=diff.mean(),
        leave_min=loo.min(),
        leave_max=loo.max(),
        patterns=len(signed),
        at_least=int((np.abs(signed) >= abs(diff.mean()) - 1e-12).sum()),
    )


def signs(source):
    frame = pd.read_csv(source / "exchange_families.csv", float_precision="round_trip")
    check = pd.read_csv(
        source / "exchange_sensitivity.csv", float_precision="round_trip"
    )
    keys = ["cluster", "model", "assignment"]
    if frame.duplicated(keys + ["family"]).any() or check.duplicated(keys).any():
        raise ValueError("Repeated exchange summaries")
    check = check.set_index(keys)
    result = []
    for key, g in frame.groupby(keys):
        old = check.loc[key]
        stats = sign_counts(g.retain - g.omit)
        if len(g) != old.families:
            raise ValueError("Missing contributing families")
        np.testing.assert_allclose(
            stats["gain"], old.family_retain - old.family_omit, rtol=0, atol=1e-12
        )
        result.append({**dict(zip(keys, key, strict=True)), **stats})
    if len(result) != len(check) or len(check) != 12:
        raise ValueError("Incomplete exchange contrasts")
    return pd.DataFrame(result)


def run(source, out, pilot=False):
    data = panel_data()
    scores, splits = read_panel(source, data[3], data[4])
    scope = check_roles(data, scores, splits, pilot)
    print(
        scope.groupby(["panel", "scope"]).agg(
            sets=("new", "size"), gained=("gained", "sum"), lost=("lost", "sum")
        )
    )
    if scope.gained.sum() or scope.lost.sum():
        raise ValueError(
            "Changed training labels. Repeat the nested fits before comparing."
        )
    if pilot:
        return
    if scope.scope.value_counts().to_dict() != {
        "development": 2,
        "outer": 10,
        "inner": 115,
    }:
        raise ValueError("Unexpected training set count")
    order = matched_order(scores)
    summary = signs(source)
    save(scope, out, "adjustment_scope.csv")
    save(order, out, "depth_concordance.csv")
    save(summary, out, "exchange_signs.csv")
    view = ["maximum_ratio", "scope", "pairs", "hits", "families", "nonhits"]
    print(
        order.pivot(index=view, columns="model", values="concordance")
        .round(4)
        .to_string()
    )
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.input, args.output, args.pilot)
