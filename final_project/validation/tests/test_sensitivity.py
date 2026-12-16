"""Cell resampling and paired split checks with fixed development roles."""

from itertools import product

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score

from final_project.validation import allocation, catalog, cohort, reliability


def test_catalog_accepts_only_the_documented_spreadsheet_date():
    published = ("A", "TFORF1932", "JUN", "B", "JUN-1", "C", "D", "E", None)
    mirror = (*published[:4], catalog.DATE, *published[5:])
    assert catalog.compare([published], [mirror]) == {"TFORF1932": "JUN"}
    for wrong in [
        published,
        mirror[:-1],
        (*mirror[:-1], "altered"),
        (*mirror[:2], "changed", *mirror[3:]),
        (*mirror[:4], "2021-06-01", *mirror[5:]),
    ]:
        with pytest.raises(ValueError):
            catalog.compare([published], [wrong])
    with pytest.raises(ValueError, match="Duplicate"):
        catalog.compare([published, published], [mirror, mirror])
    with pytest.raises(ValueError):
        catalog.compare([published], [])


def test_disjoint_halves_conserve_every_measured_cell_and_odd_counts():
    table = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8], [2, 0, 1, 0, 0, 2, 0, 2, 0]])
    a, b = reliability.partition(table, 41)
    np.testing.assert_array_equal(a + b, np.broadcast_to(table, a.shape))
    assert (a >= 0).all() and (b >= 0).all()
    assert set(a[:, 1, :].sum(1)) == {3, 4}
    np.testing.assert_array_equal(a, reliability.partition(table, 41)[0])
    for bad in (
        table - 1,
        table[:1],
        table[:, :7],
        table.astype(float),
        np.zeros_like(table),
    ):
        with pytest.raises(ValueError):
            reliability.partition(bad, 3)
    with pytest.raises(ValueError):
        reliability.partition(table, 0)


def test_vectorized_ap_reproduces_sklearn_including_ties_and_rejects_bad_draws():
    draws = np.array(list(product([0, 1], repeat=6))[1:-1])
    for s in (
        np.zeros(6),
        np.repeat([0.8, 0.5, 0.2], 2),
        np.arange(6)[::-1].astype(float),
    ):
        ap = reliability.ap_draws(draws, s)
        expected = [average_precision_score(r, s) for r in draws]
        np.testing.assert_allclose(ap, expected, rtol=0, atol=1e-14)
    for x in (draws * 2, draws * 0, draws * 0 + 1, draws[:, :4]):
        with pytest.raises(ValueError):
            reliability.ap_draws(x, s)
    with pytest.raises(ValueError):
        reliability.ap_draws(draws, s * np.nan)


def test_ties_are_not_unique_and_constant_rank_correlation_is_undefined():
    x = np.array([[1.0, 1.0, 1.0], [0.5, 1.0, 0.4], [0.6, 0.1, 0.2]])
    np.testing.assert_array_equal(reliability.unique_first(x), [False, True, False])
    xx = np.stack([x, x * 2])
    np.testing.assert_array_equal(
        reliability.unique_first(xx), np.array([[0, 1, 0]] * 2, dtype=bool)
    )
    r = reliability.rank_correlation(x, x[:, ::-1])
    assert np.isnan(r[0])
    np.testing.assert_allclose(
        r[1:], [spearmanr(row, row[::-1]).statistic for row in x[1:]]
    )


def test_equal_role_sizes_and_inner_roles_recur_without_using_responses():
    from dataclasses import replace

    data = cohort.load()
    # Only identities, families and the saved folds may affect a split.
    blank = replace(data, pooled=None, primary=None, features={}, scores=None)
    cached = {}
    seen = {}
    for (a, k, s, sets), (a2, k2, s2, sets2) in zip(
        allocation.plans(data), allocation.plans(blank), strict=True
    ):
        assert (a, k, s) == (a2, k2, s2)
        fam, gene = sets[allocation.FAMILY], sets[allocation.GENE]
        assert [len(v) for v in fam] == [len(v) for v in gene]
        for name, group in sets.items():
            np.testing.assert_array_equal(
                np.sort(np.concatenate(group)), np.arange(654)
            )
            for u, v in zip(group, sets2[name], strict=True):
                np.testing.assert_array_equal(u, v)
            seen.setdefault((a, name), []).extend(group[-1])
        groups = [set(data.families[r]) for r in fam]
        assert sum(map(len, groups)) == len(set.union(*groups)) == 43
        prev = cached.setdefault(tuple(fam[-1]), (s, *fam))
        assert prev[0] == s
        for u, v in zip(prev[1:], fam, strict=True):
            np.testing.assert_array_equal(u, v)
    assert len(cached) == 38 and len(seen) == 24
    for q in seen.values():
        np.testing.assert_array_equal(np.sort(q), np.arange(654))


def test_duplicate_or_missing_allocations_fail():
    d = cohort.load()
    scores = pd.read_csv(cohort.RESULTS / "allocation_predictions.csv.gz")
    for damaged in (
        scores[scores.allocation != 2],
        pd.concat([scores, scores.iloc[[0]]]),
    ):
        with pytest.raises((ValueError, AssertionError)):
            allocation.summarize(d, damaged)


def test_reassignment_includes_observed_assignment():
    result = reliability.recognition()
    test = result["within_family"]
    assert test["assignments"] == 720 * 2
    assert test["assignments_ge"] == 2
    assert result["strong"]["unique_first"] == result["first_of_12"] == 10
    assert result["strong"]["shuffles_ge"] == 0
    assert result["others"]["same"] == pytest.approx(0.4505332, abs=1e-6)


def test_paired_modalities_match_separate_sklearn_scores_and_loss_direction():
    """Check all 126 paired estimates independently of the scoring implementation."""
    from final_project.validation import modalities
    from final_project.validation.distribution import METRICS

    data = cohort.load()
    y = data.primary[:, 6:8] / data.primary.sum(1, keepdims=True)
    scores = pd.read_csv(
        cohort.RESULTS / "bridge_predictions.csv.gz", float_precision="round_trip"
    )
    metrics = pd.read_csv(cohort.RESULTS / "distribution_metrics.csv")
    means = metrics[metrics.repeat == "mean"].set_index(["screen", "protocol", "model"])
    table = pd.read_csv(cohort.RESULTS / "paired_modalities.csv")
    assert len(table) == 2 * 9 * (2 * len(METRICS) + 1)
    assert not table.duplicated(
        ["screen", "protocol", "model", "reference", "metric"]
    ).any()
    assert set(zip(table.model, table.reference)) == set(modalities.pairs())
    assert len(set(modalities.pairs())) == 9
    assert (table.lower <= table.upper).all()
    for row in table.itertuples():
        key = (row.screen, row.protocol)
        if row.metric == "macro_ap":
            assert row.valid == 1910 and row.screen == "primary"
            value = []
            for model in [row.model, row.reference]:
                group = scores[
                    (scores.protocol == row.protocol) & (scores.model == model)
                ]
                value.append(
                    np.mean(
                        [
                            average_precision_score(
                                y[:, k] >= 0.1,
                                part.set_index("gene").loc[data.genes, f"pred{k + 6}"],
                            )
                            for _, part in group.groupby("repeat")
                            for k in (0, 1)
                        ]
                    )
                )
            left, right = value
            delta = left - right
        else:
            assert row.valid == 2000 and row.metric in METRICS
            left, right = [
                means.at[(*key, m), row.metric] for m in (row.model, row.reference)
            ]
            delta = right - left
        np.testing.assert_allclose(
            [row.estimate, row.baseline, row.gain],
            [left, right, delta],
            atol=1e-12,
            rtol=0,
        )


def test_paired_modalities_refuse_incomplete_distribution_scores():
    from final_project.validation import modalities

    scores = pd.read_csv(cohort.RESULTS / "distribution_predictions.csv.gz")
    incomplete = scores.drop(
        scores.index[
            (scores.model == "combined_linear")
            & (scores.protocol == "matched_random")
            & (scores.screen == "primary")
        ][0]
    )
    with pytest.raises(ValueError, match="Incomplete"):
        modalities.compare(cohort.load(), incomplete, None, None)


def test_local_training_correction_is_conditional_on_supplied_rows():
    from final_project.validation.labels import adjusted

    small = np.array([[0.01, 0.1, 0.5]])
    # Adding three null tests loses the first discovery. Correcting only
    # the training row must reproduce its own p-values and calls.
    for p, first in [(small, 1), (np.vstack([small, np.ones(3)]), 0)]:
        good = np.ones(p.shape, dtype=bool)
        y, q = adjusted(p, good)
        np.testing.assert_allclose(q[0, 0], p.size * 0.01)
        assert y[0, 0] == first
        assert not adjusted(p, ~good)[0].any()
    for p in (small[:, :2], small * np.nan, small * -1, np.zeros((0, 3))):
        with pytest.raises(ValueError):
            adjusted(p, np.ones(p.shape, dtype=bool))


def test_matching_uses_same_fold_weights_hits_equally_and_counts_ties():
    from final_project.validation.labels import matched_order, MODELS

    data = pd.DataFrame(
        dict(
            gene=list("ABCDE"),
            panel="a_rescue",
            family=list("aabbc"),
            hit=[1, 0, 1, 0, 0],
            depth=[20, 25, 20, 24, 100],
            fold=[0, 0, 1, 1, 1],
        )
    )
    for m in MODELS:
        data[m] = [0.2, 0.2, 0.4, 0.1, 0.3]
    summary = (
        matched_order(data)
        .query("model=='primary_MKL' and scope=='eligible'")
        .set_index("maximum_ratio")
    )
    assert summary.loc["all", "pairs"] == 3
    assert summary.loc["within_25pct", "pairs"] == 2
    assert (summary.concordance == 0.75).all() and (summary.ties == 1).all()
    data.loc[3, "depth"] = 30
    common = matched_order(data).query("scope=='common'")
    assert (common.hits == 1).all() and (common.pairs == 1).all()
    with pytest.raises(ValueError):
        matched_order(pd.concat([data, data.iloc[[0]]]))


def test_enumeration_includes_zero_families_and_both_signs():
    from final_project.validation.labels import sign_counts

    for row in ([1, 0.4, 0.6, 0], [0, 0.4, 1, 0.6]):
        result = sign_counts(row)
        assert (result["patterns"], result["at_least"], result["zero"]) == (16, 4, 1)
        assert np.isclose(result["leave_min"], 1 / 3) and np.isclose(
            result["leave_max"], 2 / 3
        )
    assert sign_counts([0, 0, 0])["at_least"] == 8
    assert sign_counts([1, -1])["at_least"] == 4
    for bad in ([], [np.nan, 1], [0.2], [0.1, 2]):
        with pytest.raises(ValueError):
            sign_counts(bad)


def test_result_files_keep_existing_bytes_and_publish_only_finished_output(tmp_path):
    cohort.save(pd.DataFrame({"p": [0.5]}), tmp_path, "estimates.csv.gz")
    original = (tmp_path / "estimates.csv.gz").read_bytes()
    with pytest.raises(FileExistsError):
        cohort.save(pd.DataFrame({"p": [0.0]}), tmp_path, "estimates.csv.gz")
    assert (tmp_path / "estimates.csv.gz").read_bytes() == original
    assert pd.read_csv(tmp_path / "estimates.csv.gz").p.tolist() == [0.5]
    with pytest.raises(ValueError):
        cohort.save_json({"p": np.inf}, tmp_path, "bad.json")
    assert not (tmp_path / "bad.json").exists()
    with pytest.raises(ValueError):
        cohort.save_json({}, tmp_path, "../other.json")
    with pytest.raises(FileExistsError):
        with cohort.new_file(tmp_path, "race.txt") as staged:
            staged.write_text("slow writer")
            (tmp_path / "race.txt").write_text("early writer")
    assert (tmp_path / "race.txt").read_text() == "early writer"
    assert {s.name for s in tmp_path.iterdir()} == {"race.txt", "estimates.csv.gz"}
