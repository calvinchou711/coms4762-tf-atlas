"""Prospective corrections used only on development data.

Keep the original Stage 5 worker entry points byte-identical to their sealed
source release. The local sensitivity uses Frobenius-isometric log covariance
coordinates, an additional signed RBF MMD estimate and the original cell cap.
"""
import hashlib

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from final_project.gcp_nextgen.regime_b_baselines import GRID, krr_grid

Z = [f"z{i}" for i in range(32)]


def spectral(matrix, transform):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * transform(values)) @ vectors.T


def symmetric_vector(matrix):
    """Vectorize a symmetric matrix isometrically for the Frobenius norm."""
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.ndim != 2 or not matrix.size or matrix.shape[0] != matrix.shape[1]
            or not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T)):
        raise ValueError("Expected a finite symmetric matrix")
    i, j = np.triu_indices(len(matrix))
    return matrix[i, j] * np.where(i == j, 1.0, np.sqrt(2.0))


def symmetric_matrix(vector, d):
    i, j = np.triu_indices(d)
    if d < 1 or np.shape(vector) != (len(i),) or not np.isfinite(vector).all():
        raise ValueError("Invalid symmetric matrix coordinates")
    sym = np.empty((d, d))
    sym[i, j] = sym[j, i] = vector / np.where(i == j, 1.0, np.sqrt(2.0))
    return sym


def moments(cloud, prior=32.0):
    """Regularized covariance exists even when a low-coverage TF has exactly one cell."""
    if (cloud.ndim != 2 or not cloud.size or not np.isfinite(cloud).all()
            or prior <= 0 or not np.isfinite(prior)):
        raise ValueError("Need a finite cloud and positive covariance prior")
    mu = cloud.mean(axis=0)
    centered = cloud - mu
    dim = len(mu)
    cov = (centered.T @ centered + prior * np.eye(dim)) / (len(cloud) + prior)
    target = np.r_[mu, symmetric_vector(spectral(cov, np.log))]
    whitened = centered @ spectral(cov, lambda v: 1 / np.sqrt(v))
    return target, whitened


def colored_cloud(target, residuals, log_bounds):
    d = residuals.shape[1]
    sym = symmetric_matrix(target[d:], d)
    root = spectral(sym, lambda v: np.exp(0.5 * np.clip(v, *log_bounds)))
    return target[:d] + residuals @ root


def fit_batch(frames, index, views, families, query, batch):
    training = []
    all_targets = np.full((len(index), len(Z) + len(Z) * (len(Z) + 1) // 2), np.nan)
    bank = []
    spectrum = []
    for gene, frame in frames.groupby("gene", observed=True, sort=True):
        coordinates = frame[Z].to_numpy(dtype="f8")
        pos = index.get_loc(gene)
        target, residual = moments(coordinates)
        training.append(pos)
        all_targets[pos] = target
        z = symmetric_matrix(target[len(Z):], len(Z))
        spectrum.extend(np.linalg.eigvalsh(z)[[0, -1]])
        # Give each training TF equal mass in the empirical residual mixture.
        seed = int.from_bytes(
            hashlib.sha256(f"483|template|{batch}|{gene}".encode()).digest()[:8], "big"
        )
        rng = np.random.default_rng(seed)
        selected = rng.choice(len(residual), 64, replace=len(residual) < 64)
        bank.append(residual[selected])
    training = np.array(training)
    if (
        np.intersect1d(training, query).size
        or not np.isfinite(all_targets[training]).all()
    ):
        raise ValueError("invalid conditional training scope")
    bank = np.vstack(bank)
    bank -= bank.mean(axis=0)
    gram = bank.T @ bank / len(bank)
    bank = bank @ spectral(gram, lambda v: 1 / np.sqrt(np.maximum(v, 1e-8)))
    # Choose among the same three-view KRR kernels/alphas as the ranking study.
    # Score only distribution-training TFs by their mean/covariance coordinates.
    error = np.zeros(len(GRID))
    for train, tune in KFold(3, shuffle=True, random_state=483).split(training):
        fit_ids, inner = training[train], training[tune]
        preds = krr_grid(views, all_targets, fit_ids, inner)
        error += np.square(preds - all_targets[inner]).sum(axis=(1, 2))
    best = int(np.argmin(error))
    krr = krr_grid(views, all_targets, training, query)[best]
    # Multi-label family identity; unannotated training/query TFs have an empty
    # indicator row. An unseen family at query time contributes no coefficient.
    vocab = sorted(set().union(*(families[index[i]] for i in training)))
    fam = np.array([[f in families[g] for f in vocab] for g in index], dtype=float)
    ridge = Ridge(alpha=10, solver="cholesky").fit(fam[training], all_targets[training])
    predicted = {
        "shared_template": np.repeat(
            all_targets[training].mean(axis=0, keepdims=True), len(query), axis=0
        ),
        "family_ridge": ridge.predict(fam[query]),
        "three_input_krr": krr,
    }
    return (
        predicted,
        bank,
        (min(spectrum), max(spectrum)),
        {
            "training_genes": len(training),
            "training_cells": len(frames),
            "three_view_degree_alpha": list(GRID[best]),
            "training_only_tuning_squared_error_by_grid": error.tolist(),
            "family_columns": len(vocab),
        },
    )


def mmd_estimators(kxx, kyy, kxy):
    """Return the empirical squared MMD and its signed two-sample U estimate.

    The U version removes within-sample self-pairs. It is unbiased under iid
    independent samples at a fixed kernel, assumptions not implied by this assay.
    """
    n = len(kxx)
    if n < 1 or any(k.shape != (n, n) or not np.isfinite(k).all() for k in (kxx, kyy, kxy)):
        raise ValueError("Expected three finite kernel matrices")
    cross = 2 * kxy.mean()
    v = kxx.mean() + kyy.mean() - cross
    if n < 2:
        return float(v), None
    u = ((kxx.sum() - np.trace(kxx) + kyy.sum() - np.trace(kyy)) / (n * (n-1)) - cross)
    return float(v), float(u)


def metrics(x, y, directions, rbf_sq, *, include_unbiased=True):
    if (
        x.ndim != 2
        or x.shape != y.shape
        or not x.size
        or len(x) > 500
        or directions.ndim != 2 or not directions.size or x.shape[1] != directions.shape[0]
        or not np.isfinite(directions).all() or not np.isfinite(rbf_sq)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
        or rbf_sq <= 0
    ):
        raise ValueError(
            "need equal finite clouds (1–500 cells), directions and positive training bandwidth"
        )
    cross = cdist(x, y, "sqeuclidean")
    xx = cdist(x, x, "sqeuclidean")
    yy = cdist(y, y, "sqeuclidean")
    ii, jj = linear_sum_assignment(cross)
    v, u = mmd_estimators(*(np.exp(-dist / (2 * rbf_sq)) for dist in (xx, yy, cross)))
    result = {
        "exact_W2_squared": float(cross[ii, jj].mean()),
        "sliced_W2_squared": float(
            np.square(
                np.sort(x @ directions, axis=0) - np.sort(y @ directions, axis=0)
            ).mean()
        ),
        "energy_distance": float(
            2 * np.sqrt(cross).mean() - np.sqrt(xx).mean() - np.sqrt(yy).mean()
        ),
        "rbf_MMD_squared": v,
    }
    if include_unbiased:
        result["rbf_MMD_squared_U"] = u
    return result


