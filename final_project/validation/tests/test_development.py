"""Independent checks for the new distribution and calibration analyses."""
import hashlib
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
import torch

from final_project.lineage_gpu.train import profiles
from final_project.validation import cohort, distance, distribution as d, ranking as r


def test_fine_profiles_handle_zero_projection_without_changing_positive_rows():
    z = torch.tensor([[0.,-2.,-3.],[4.,3.,-1.]])
    out = profiles(z)
    torch.testing.assert_close(out[0].square(), torch.ones(3)/3)
    torch.testing.assert_close(out[1], torch.tensor([.8,.6,0.]))
    torch.testing.assert_close(out.square().sum(1), torch.ones(2))
    with pytest.raises(ValueError):
        profiles(z*float("nan"))


def test_symmetric_isometry_inverse_and_cloud_reconstruction():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(15, 4))
    y = x.T @ x
    a = distance.symmetric_vector(y)
    assert np.linalg.norm(a) == pytest.approx(np.linalg.norm(y, "fro"))
    np.testing.assert_allclose(distance.symmetric_matrix(a, 4), y)
    target, white = distance.moments(x)
    np.testing.assert_allclose(distance.colored_cloud(target, white, (-50, 50)), x, atol=1e-12)
    with pytest.raises(ValueError):
        distance.symmetric_vector(x)


def test_mmd_diagonal_and_finite_cloud_cap():
    x = np.array([[0.],[1.],[3.]])
    kernels = np.exp(-cdist(x,x, "sqeuclidean")/2)
    m = distance.metrics(x, x[::-1], np.eye(1), 1.)
    for k,v in m.items():
        if k.endswith("_U"):
            off_diagonal = kernels[~np.eye(len(x),dtype=bool)].mean()
            assert v == pytest.approx(2*(off_diagonal-kernels.mean()))
            assert v < 0.
        else:
            assert v == pytest.approx(0., abs=1e-14)
    one = distance.metrics(x[:1], x[-1:], np.eye(1), 1.)
    assert one["rbf_MMD_squared_U"] is None
    assert one["exact_W2_squared"] == 9.
    for n in (0,501):
        with pytest.raises(ValueError):
            distance.metrics(np.zeros((n,1)), np.ones((n,1)), np.eye(1), 1.)


def test_weighted_kernel_against_primal_ridge_and_family_intercept():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(25, 7))
    y = rng.uniform(size=(25, 2))
    fit, q = np.arange(20), np.arange(20,25)
    w = rng.uniform(.25,1.,len(fit))
    pred, mu = r.weighted_fit(x @ x[fit].T, y[fit], w)
    model = Ridge(alpha=.2).fit(x[fit],y[fit],sample_weight=w)
    np.testing.assert_allclose(pred, model.predict(x[q]), atol=1e-12)
    np.testing.assert_allclose(mu, np.average(y[fit], weights=w, axis=0))
    families = np.array(list("a"*15+"b"*3+"ccabcdd"))
    z = (families[:,None] == np.unique(families[fit])).astype(float)
    family = Ridge(alpha=10).fit(z[fit],y[fit])
    pred, intercept = r.family_ridge(families,fit,q,y)
    np.testing.assert_allclose(pred, family.predict(z[q]))
    np.testing.assert_allclose(intercept, family.intercept_)
    np.testing.assert_array_equal(r.percentile(np.ones((3,2))),np.full((3,2),.5))
    np.testing.assert_array_equal(r.percentile(np.ones((5,2))),np.full((5,2),.5))


def test_cohort_training_only_and_folds():
    c = cohort.load()
    assert (len(c.genes), len(set(c.families))) == (654, 43)
    assert not (set(c.genes) & cohort.identities("primary")[1])
    for (protocol, repeat), values in c.folds.items():
        for k in range(5):
            tr, val, query = d.split(values,c.families,protocol,repeat,k)
            np.testing.assert_array_equal(np.sort(np.r_[tr,val,query]), np.arange(654))
            if protocol == "family_disjoint":
                assert not set(c.families[tr]) & set(c.families[np.r_[val,query]])
    bad = c.folds.copy()
    bad["family_disjoint",0] = c.folds["matched_random",0]
    with pytest.raises(ValueError):
        cohort.check_folds(bad, c.families)
    w = d.family_weights(c.families,draws=7)
    np.testing.assert_allclose(w.sum(1),1)
    for label in set(c.families):
        block = w[:,c.families==label]
        assert (block == block[:, :1]).all()


def test_all_candidates_selected_by_validation_only_and_metrics_match():
    tuning = pd.read_csv(cohort.RESULTS/"distribution_tuning.csv.gz")
    assert len(tuning) == 1680 and tuning.selected.sum() == 840
    keys = ["protocol", "repeat", "fold", "screen", "model"]
    for _, z in tuning.groupby(keys):
        assert sorted(z.seed.unique()) == list(d.SEEDS)
        assert sorted(z.decay.unique()) == list(d.DECAYS)
        assert len(z.drop_duplicates(["seed","decay"])) == len(z) == 6
        selected = z.loc[z.selected]
        assert (selected.decay == z.groupby("decay").cross_entropy.mean().idxmin()).all()
    c = cohort.load()
    scores = pd.read_csv(cohort.RESULTS/"distribution_predictions.csv.gz",float_precision="round_trip")
    means = pd.read_csv(cohort.RESULTS/"distribution_metrics.csv")
    assert len(scores) == 654*4*9*2
    for (screen,scheme,model,rep), z in scores.groupby(["screen","protocol","model","repeat"]):
        z = z.sort_values("gene")
        np.testing.assert_array_equal(z.gene,c.genes)
        np.testing.assert_array_equal(z.fold,c.folds[scheme,rep])
        counts = getattr(c,screen)
        y = counts / counts.sum(1, keepdims=True)
        p = z[d.PRED].to_numpy()
        np.testing.assert_allclose(p.sum(1),1, atol=1e-7)
        check = means.loc[(means.screen==screen)&(means.protocol==scheme)&
                          (means.model==model)&(means.repeat==str(rep))]
        assert len(check) == 1
        assert check.mae_pp.item() == pytest.approx(100*np.abs(p-y).mean())
        assert check.diff_mae_pp.item() == pytest.approx(100*np.abs(p-y)[:,6:].mean())


def test_optimized_interpreter_cannot_skip_integrity(tmp_path):
    folder = tmp_path/"inputs"
    folder.mkdir()
    digest = hashlib.sha256(b"expected").hexdigest()
    (tmp_path/"inputs.sha256").write_text(digest+"  inputs/payload\n")
    (folder/"payload").write_bytes(b"corrupt")
    code = ("from final_project.rebuilt_paper.analysis.integrity import verify_inputs;"
            "import sys; verify_inputs(sys.argv[1])")
    check = subprocess.run([sys.executable,"-O","-c",code,str(tmp_path)],cwd=cohort.ROOT,
                           capture_output=True,text=True)
    assert check.returncode != 0 and "digest mismatch" in check.stderr
