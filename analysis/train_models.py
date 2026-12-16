"""Course copy of the shared numerical definitions from analysis/train_models.py."""
# Full source SHA-256 0a1812e9ffb685cf69b09426177ce9f34b9063607770ee35854a1d75219811ce
import numpy as np
import torch
from scipy.stats import fisher_exact, spearmanr
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def whiten_features(x, train_idx):
    """Fit on training rows only. Reject unsupported components before whitening."""
    x = np.asarray(x, dtype=float)
    train_idx = np.asarray(train_idx)
    if (x.ndim != 2 or train_idx.ndim != 1 or train_idx.dtype.kind not in "iu"
            or (train_idx < 0).any() or (train_idx >= len(x)).any()):
        raise ValueError("Expected a matrix and valid training row indices")
    components = min(64, x.shape[1], len(train_idx) - 1)
    if components < 1 or not np.isfinite(x).all() or len(set(train_idx)) != len(train_idx):
        raise ValueError("Need distinct training rows and finite features")
    scaler = StandardScaler().fit(x[train_idx])
    scaled = scaler.transform(x)
    if not np.any(scaler.var_ > 0):
        raise ValueError("Cannot whiten a constant training matrix")
    pca = PCA(n_components=components, svd_solver="full", whiten=True).fit(scaled[train_idx])
    tol = np.finfo(float).eps * max(scaled[train_idx].shape) * pca.singular_values_[0]
    if pca.singular_values_[-1] <= tol or not np.isfinite(pca.explained_variance_).all():
        raise ValueError("Insufficient training rank for whitening")
    projected = pca.transform(scaled).astype(np.float32)
    if not np.isfinite(projected).all():
        raise ValueError("Non-finite whitened features")
    return projected, scaler, pca


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected a finite vector of p-values in [0, 1]")
    if not p.size:
        return p.copy()
    order = np.argsort(p)
    q_sorted = np.minimum.accumulate((p[order] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(q_sorted, 1)
    return q


def enrichment(counts, controls, tested_idx=None):
    """Exploratory cell-count enrichment, not replicate-level causal evidence."""
    counts, controls = np.asarray(counts), np.asarray(controls)
    n, k = counts.shape
    if controls.shape != (k,) or not n or any(
        not np.isfinite(x).all() or (x < 0).any() or (x != np.floor(x)).any()
        for x in (counts, controls)
    ) or controls.sum() == 0 or (counts.sum(1) == 0).any():
        raise ValueError("Expected nonnegative integer counts with positive totals")
    total = counts.sum(1)
    control_total = controls.sum()
    observed = np.log2((counts + .5) / (total[:, None] - counts + .5)) - np.log2((controls + .5) / (control_total - controls + .5))
    tested_idx = list(range(k) if tested_idx is None else tested_idx)
    if not tested_idx or len(set(tested_idx)) != len(tested_idx) or not set(tested_idx) <= set(range(k)):
        raise ValueError("Invalid or duplicate enrichment endpoints")
    p = np.full((n, k),np.nan)
    for i in range(n):
        for c in tested_idx:
            p[i, c] = fisher_exact([[counts[i,c], total[i]-counts[i,c]], [controls[c],control_total-controls[c]]], alternative="greater").pvalue
    q = np.full_like(p,np.nan)
    q[:,tested_idx] = bh_adjust(p[:,tested_idx].ravel()).reshape(n,len(tested_idx))
    # A twofold odds increase and BH-adjusted one-sided Fisher P < .05.
    labels = np.full_like(p,np.nan)
    labels[:,tested_idx] = ((observed[:,tested_idx] >= 1) & (q[:,tested_idx] < .05)).astype(float)
    return observed, labels, p, q


def correlation(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite inputs to Spearman correlation")
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(spearmanr(x, y).statistic)


def fit_model(x_train, y_train, x_val, y_val, hidden, weight_decay, seed, diff_idx):
    if (any(u.ndim != 2 or not u.size or not np.isfinite(u).all()
            for u in (x_train, y_train, x_val, y_val))
            or len(x_train) != len(y_train) or len(x_val) != len(y_val)
            or x_train.shape[1] != x_val.shape[1] or y_train.shape[1] != y_val.shape[1]
            or any((u < 0).any() or not np.allclose(u.sum(1), 1) for u in (y_train, y_val))):
        raise ValueError("Expected finite, nonempty training and validation rows")
    torch.manual_seed(seed)
    model = (torch.nn.Sequential(torch.nn.Linear(x_train.shape[1],hidden), torch.nn.ReLU(),torch.nn.Dropout(.25),torch.nn.Linear(hidden,y_train.shape[1]))
             if hidden else torch.nn.Linear(x_train.shape[1],y_train.shape[1]))
    output_layer=model[-1] if hidden else model
    with torch.no_grad():
        output_layer.weight.zero_()
        output_layer.bias.copy_(torch.tensor(np.log(np.maximum(y_train.mean(axis=0),1e-6)),dtype=torch.float32))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003 if hidden else .01,weight_decay=weight_decay)
    xt=torch.tensor(x_train,dtype=torch.float32)
    yt=torch.tensor(y_train,dtype=torch.float32)
    xv=torch.tensor(x_val,dtype=torch.float32)
    best_loss=np.inf
    best_state=None
    best_epoch=0
    for epoch in range(1,501):
        model.train()
        optimizer.zero_grad()
        logits=model(xt)
        loss=-(yt*torch.log_softmax(logits,dim=1)).sum(dim=1).mean()
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred=torch.softmax(model(xv),dim=1).numpy()
        val_loss=float(-(y_val*np.log(np.maximum(pred,1e-12))).sum(axis=1).mean())
        if not np.isfinite(val_loss):
            raise ArithmeticError("Non-finite validation cross-entropy")
        if val_loss < best_loss - 1e-6:
            best_loss=val_loss
            best_epoch=epoch
            best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=60:
            break
    if best_state is None:
        raise ArithmeticError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(): pred=torch.softmax(model(xv),dim=1).numpy()
    rhos=[correlation(y_val[:,c],pred[:,c]) for c in diff_idx]
    score=np.mean(rhos) if all(r is not None for r in rhos) else -1.
    return model,{"hidden_units":hidden,"dropout":.25 if hidden else 0,"weight_decay":weight_decay,"best_epoch":best_epoch,"epochs_run":epoch,"early_stopping_metric":"validation_cross_entropy","validation_cross_entropy":best_loss,"output_initialization":"zero weights, log training mean probability bias","validation_macro_differentiated_spearman":float(score),"parameter_count":sum(p.numel() for p in model.parameters())}
