"""Controls for the retrospective comparisons on development genes."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import fisher_exact
from sklearn.metrics import average_precision_score

from final_project.gcp_nextgen.regime_b_baselines import krr_grid
from final_project.validation import (
    bridge,
    cohort,
    depth,
    effects,
    exchange,
    ranking,
    transfer,
)


def small():
    rng = np.random.default_rng(682)
    names = np.array([f"FA{i // 5}_{i}" for i in range(25)])
    fam = np.repeat(["A", "B", "C", "D", "E"], 5)
    X = [rng.normal(size=(25, d)) for d in (6, 9, 7)]
    y = rng.dirichlet([1, 1, 9], size=25)[:, :2]
    return SimpleNamespace(
        genes=names,
        fam=fam,
        X=X,
        families=fam,
        y=y,
        features=dict(zip(("esm2", "genept", "esmc"), X, strict=True)),
    )


def test_same_fit_ranking_and_exchange_do_not_read_withheld_outcomes():
    data = small()
    tr, q = np.arange(15), np.arange(20, 25)
    r = bridge.predict_controls(data, tr, q, data.y)
    a = exchange.estimates(data, tr, q)
    assert set(r) == set(bridge.FIXED)
    np.testing.assert_allclose(a["kernel"], r["fixed_3"])
    np.testing.assert_allclose(a["prefix"], r["prefix3"])
    data.y[15:] = np.nan
    for model, pred in bridge.predict_controls(data, tr, q, data.y).items():
        np.testing.assert_array_equal(pred, r[model])
    for model, pred in exchange.estimates(data, tr, q).items():
        np.testing.assert_array_equal(pred, a[model])
    data.y[0] = np.nan
    with pytest.raises(ValueError):
        bridge.predict_controls(data, tr, q, data.y)


@pytest.mark.parametrize("grouped", [True, False])
def test_inner_selection_never_depends_on_outer_query(grouped):
    data = small()
    tr, q = np.arange(20), np.arange(20, 25)
    y = (data.y[tr, 0] > 0.1).astype(int)

    def run():
        return transfer.nested(data.genes, data.fam, data.X, tr, q, y, grouped, 484)

    before = run()
    # A perturbation of one outer feature can affect that prediction, not the
    # chosen hyperparameters, trained intercept or any other query's score.
    for x in data.X:
        x[q[0]] += 1000
    after = run()
    np.testing.assert_allclose(before[0][1:], after[0][1:], atol=1e-13)
    np.testing.assert_allclose(before[1], after[1], atol=1e-13)
    pd.testing.assert_frame_equal(before[2], after[2])
    np.testing.assert_array_equal(before[3], after[3])
    selections, inner = before[2:]
    assert selections.selected_kernel.sum() == selections.selected_pipeline.sum() == 1
    assert (
        selections[selections.selected_pipeline].inner_ap.item()
        == selections.inner_ap.max()
    )
    if grouped:
        assert len(set(inner)) == 4
        for f in np.unique(data.fam[tr]):
            assert len(set(inner[data.fam[tr] == f])) == 1


def test_rescue_roles_indices_and_feature_coverage():
    data = small()
    tr, q = np.arange(20), np.arange(20, 25)
    y = np.arange(20) % 2
    for r in ([0], [25], [-1], [], [20, 20], [21.5], [True]):
        with pytest.raises(ValueError):
            transfer.nested(data.genes, data.fam, data.X, tr, r, y, True, 483)
        with pytest.raises(ValueError):
            krr_grid(data.X, data.y, tr, r)
    with pytest.raises(ValueError):
        transfer.nested(data.genes, data.fam, data.X, tr, q, y * 0, True, 483)
    with pytest.raises(ValueError):
        transfer.nested(data.genes, data.fam, data.X, tr, q, y[:, None], True, 483)
    with pytest.raises(ValueError):
        transfer.nested(np.repeat("X", 25), data.fam, data.X, tr, q, y, True, 483)
    with pytest.raises(ValueError):
        ranking.fit_kernel([data.X[0], data.X[1][:-1]], tr, q)
    with pytest.raises(ValueError):
        krr_grid([data.X[0][:-1]], data.y, tr, q)
    data.fam[20] = "A"
    with pytest.raises(ValueError, match="overlap"):
        transfer.nested(data.genes, data.fam, data.X, tr, q, y, True, 483)


def test_exchange_strata_shortages_and_alternatives():
    x = np.random.default_rng(5).normal(size=(16, 3))
    lab = np.arange(16) % 4
    rel = np.arange(4)
    eligible = np.arange(4, 16)
    before = list(exchange.match_options(x, lab, rel, eligible, 1, 0))
    after = list(exchange.match_options(x, lab, rel, eligible, 1, 0))
    assert [row[0] for row in before] == ["minimum", "seed_4762", "seed_4763"]
    assert not list(
        exchange.match_options(x, lab, rel, eligible[lab[eligible] != 1], 1, 0)
    )
    for (_, ids, cost), (_, other, value) in zip(before, after, strict=True):
        assert set(ids) <= set(eligible) and len(set(ids)) == len(rel)
        np.testing.assert_array_equal(lab[rel], lab[ids])
        np.testing.assert_array_equal(ids, other)
        np.testing.assert_allclose(cost, value)
        np.testing.assert_allclose(cost, ((x[rel] - x[ids]) ** 2).sum(1))
        assert cost.sum() >= before[0][2].sum() - 1e-10


def test_rescue_prediction_scores_and_assignment_coverage():
    s = pd.read_csv(
        cohort.RESULTS / "transfer_scores.csv.gz", float_precision="round_trip"
    )
    choices = pd.read_csv(cohort.RESULTS / "transfer_choices.csv")
    splits = pd.read_csv(cohort.RESULTS / "transfer_splits.csv.gz")
    stats = pd.read_csv(cohort.RESULTS / "transfer_summary.csv")
    s = s[s.pooling == "raw"]
    a = s[s.panel == "a_rescue"]
    b = s[s.panel == "b_rescue"]
    assert len(a) == 163 and len(b) == 141 and a.hit.sum() == b.hit.sum() == 16
    assert set(b.gene) < set(a.gene) and not (
        set(a.gene) & cohort.identities("primary")[1]
    )
    for name, f in (
        ("a_rescue", a),
        ("a_on_b", a[a.gene.isin(b.gene)]),
        ("b_rescue", b),
    ):
        assert f.gene.is_unique
        for method in transfer.MODELS:
            row = stats.query(
                "panel==@name and model==@method and pooling=='raw' and unit=='family'"
            )
            assert average_precision_score(f.hit, f[method]) == pytest.approx(
                row.AP.item()
            )
        if name == "a_on_b":
            continue
        for k, q in f.groupby("fold"):
            roles = splits.query("panel==@name and fold==@k")
            assert roles.gene.is_unique and set(roles.gene) == set(f.gene) - set(q.gene)
            z = choices.query("panel==@name and fold==@k")
            pick = z[z.selected_pipeline]
            assert pick.method.item().startswith("krr_")
            assert pick.inner_ap.item() == z.inner_ap.max()
            assert np.array_equal(q.rescue_nested, q.rescue_KRR)
            if name == "b_rescue":
                g = roles.join(f.set_index("gene").family, on="gene")
                assert not set(q.family) & set(g.family)
                assert g.groupby("family").inner.nunique().max() == 1


def test_distribution_effects_reconstruct_and_fail_on_duplicate_gene():
    c = cohort.load()
    frame = pd.read_csv(
        cohort.RESULTS / "distribution_predictions.csv.gz", float_precision="round_trip"
    )
    e = effects.matched_loss(c, frame, "pooled")
    d = {
        name: (x["training_mean"] - x["combined_mlp"])[:, 6:].mean(1)
        for name, x in e.items()
    }
    v = d["matched_random"] - d["family_disjoint"]
    df = pd.read_csv(cohort.RESULTS / "distribution_effects.csv")
    r = df.query(
        "screen=='pooled' and reference=='training_mean' and states=='6-8' and comparison=='gene_minus_family'"
    ).iloc[0]
    assert r.gain_pp == pytest.approx(v.mean())
    q = [v[c.families != key].mean() for key in set(c.families)]
    assert min(q) == pytest.approx(r.leave_one_out_min)
    assert max(q) == pytest.approx(r.leave_one_out_max)
    one = frame.query("screen=='pooled' and model=='combined_mlp'").iloc[:1]
    with pytest.raises(AssertionError):
        effects.matched_loss(c, pd.concat([frame, one]), "pooled")


def test_depth_detection_is_discrete_and_matches_exact_fisher():
    for n in [20, 26, 79, 235, 236, 492]:
        b = depth.min_counts(n)

        def passes(k):
            p = fisher_exact([[k, n - k], [141, 1859]], alternative="greater").pvalue
            return (
                p < 0.05 * 22 / 774
                and ((k + 0.5) / (n - k + 0.5)) * (1859.5 / 141.5) >= 2
            )

        assert passes(b) and not passes(b - 1)
    values = depth.rounding_examples()
    assert values == {
        "2.0": {"floor": 236, "nearest": 224},
        "2.5": {"floor": 120, "nearest": 104},
    }
    table = depth.conditional_examples()
    assert 0 < table.query("odds_ratio==2 and depth==79").iloc[0]["tail"] < 0.11
    for bad in (0, 1.5, True, -3):
        with pytest.raises(ValueError):
            depth.min_counts(bad)
    for bad in [np.inf, np.nan, 0, -1]:
        with pytest.raises(ValueError):
            depth.transformed_constant(np.ones((1, 9)) / 9, bad)
    p = np.random.default_rng(50).dirichlet(np.ones(9), size=4)
    np.testing.assert_allclose(depth.transformed_constant(p, 1), p.mean(0))
    np.testing.assert_allclose(depth.transformed_constant(p[:1], 4), p[0])


def test_projection_excludes_all_holdouts():
    p, quarantine, _ = cohort.identities("primary")
    union = set(p) | set(cohort.identities("rescue")[0])
    complete = pd.read_csv(cohort.DEVELOPMENT / "pooled.csv")
    assert set(complete.gene) == union and complete.gene.is_unique
    assert not set(pd.read_csv(cohort.DEVELOPMENT / "rescue.csv").gene) & quarantine
    with pytest.raises(ValueError):
        cohort.counts([next(iter(quarantine))], quarantine)
    with pytest.raises(ValueError):
        cohort.counts([p[0], p[0]], quarantine)


def test_split_contrasts_share_family_draws_and_exclude_undefined_ap(tmp_path):
    from final_project.rebuilt_paper.analysis.ap_metrics import weights

    d = small()
    y = np.zeros((len(d.genes), 2), dtype=bool)
    y[[0, 1, 2, 6], 0] = True
    y[[4, 13], 1] = True
    scores = []
    for r, method in enumerate(
        ["family_disjoint", "matched_random", "matched_random", "matched_random"]
    ):
        scores.append(
            pd.DataFrame(
                {
                    "gene": d.genes,
                    "protocol": method,
                    "repeat": max(0, r - 1),
                    "pooling": "raw",
                    "model": "KRR",
                    "pred6": np.arange(25) % (r + 2),
                    "pred7": np.arange(25)[::-1] % (r + 3),
                }
            )
        )
    all_scores = pd.concat(scores)
    ranking.uncertainty(all_scores, d, y, tmp_path)
    result = pd.read_csv(tmp_path / "primary_split_gaps.csv").squeeze()
    samples = weights(d.families, seed=709)
    valid = samples[((samples @ y) > 0).all(1)]
    assert len(valid) == result.valid < result.draws == 2000

    # Collapse identical draws in this small example and independently repeat
    # rows in each family. Compute AP with scikit-learn, preserving score ties.
    def gap(w):
        ix = np.repeat(np.arange(25), w)
        points = [
            np.mean(
                [
                    average_precision_score(y[ix, j], z[col].to_numpy()[ix])
                    for j, col in enumerate(["pred6", "pred7"])
                ]
            )
            for z in scores
        ]
        return np.mean(points[1:]) - points[0]

    unique, counts = np.unique(valid, axis=0, return_counts=True)
    values = np.repeat([gap(w) for w in unique], counts)
    assert result.gene_minus_family == pytest.approx(gap(np.ones(25, dtype=int)))
    np.testing.assert_allclose(
        [result.low, result.high], np.quantile(values, [0.025, 0.975])
    )
    with pytest.raises(ValueError, match="Incomplete repeated"):
        ranking.uncertainty(pd.concat(scores[:-1]), d, y, tmp_path / "missing")
    with pytest.raises(ValueError, match="Unpaired"):
        ranking.uncertainty(scores[0], d, y, tmp_path / "one")
