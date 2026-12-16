"""Fit 25 conditional fractions using nested primary folds. No rescue labels are loaded."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VIEWS = ("esmc6b", "esm3_struct", "genept")
PENALTIES = (500., 100., 20., 2., .2)
EPOCHS = (0, 5, 15, 40, 100)
SEEDS = (483,484,485)
WEIGHTS = sorted([(a/4,b/4,(4-a-b)/4) for a in range(5) for b in range(5-a)],
                 key=lambda w: sum(z*z for z in w))
GRID = [(p,w) for p in PENALTIES for w in WEIGHTS]


def profiles(x):
    """Convert unconstrained coordinates to nonnegative unit vectors."""
    if not x.ndim or not x.shape[-1] or not x.is_floating_point() or not torch.isfinite(x).all():
        raise ValueError("Expected finite, nonempty profile coordinates")
    positive = x.clamp_min(0)
    # Coordinates are square roots of probabilities. A zero projection has
    # no preferred category, so use equal mass across the available states.
    positive = torch.where(positive.amax(dim=-1, keepdim=True) > 0, positive,
                           torch.ones_like(positive))
    return positive / torch.linalg.vector_norm(positive, dim=-1, keepdim=True)


def gram_and_pcs(x, fit, query):
    """Training z-scores and row-normalized features. PCA sees the current training rows only."""
    ref = x[fit]
    scale, center = torch.std_mean(ref, dim=0, correction=0)
    rows = F.normalize((x[torch.cat([fit, query])] - center) / scale.clamp_min(1e-8), dim=1)
    gram = rows @ rows[:len(fit)].T
    centered = gram - gram.mean(dim=1, keepdim=True)
    centered -= centered[:len(fit)].mean(dim=0,keepdim=True)
    # Eigendecomposition of the training part gives a dual PCA projection
    # that can be applied to queries without fitting a second decomposition.
    n = len(fit)
    vals, basis = torch.linalg.eigh(centered[:n])
    vals, basis = vals[-32:], basis[:,-32:]
    signs = torch.sign(basis.gather(0, basis.abs().argmax(dim=0, keepdim=True)))
    pcs = (centered @ (basis*signs)) * (np.sqrt(n) / vals.clamp_min(1e-8))
    return gram, pcs.float()


def kernels(grams, target):
    """Solve all centered, quadratic kernel ridge problems with an unpenalized intercept."""
    n = len(target)
    mean = target.mean(dim=0)
    y = target - mean
    eye = torch.eye(n, device=target.device, dtype=target.dtype)
    weights = target.new_tensor(WEIGHTS)
    gram = torch.einsum('wv,vij->wij',weights,torch.stack(grams))
    k = ((gram+1)*.5).square()
    k = k - k.mean(dim=2,keepdim=True)
    k = k - k[:,:n].mean(dim=1,keepdim=True)
    output = []
    for alpha in PENALTIES:
        L = torch.linalg.cholesky(k[:,:n]+alpha*eye)
        coeff = torch.cholesky_solve(y.expand(len(WEIGHTS),-1,-1),L)
        output.append(profiles(mean + k[:,n:] @ coeff))
    return torch.cat(output,dim=0)


def neural(pcs, target):
    """Three fixed seeds, with model selection on inner-fold predictions only."""
    x = torch.cat(pcs,dim=1)
    n = len(target)
    y = target.float()
    mean = y.mean(dim=0)
    residual = y - mean
    results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[1],64), nn.GELU(), nn.Dropout(.5), nn.Linear(64,25))
        nn.init.zeros_(net[-1].weight)
        nn.init.zeros_(net[-1].bias)
        net = net.to(x.device)
        opt = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.1)
        snapshots = []
        for epoch in range(max(EPOCHS)+1):
            if epoch in EPOCHS:
                net.eval()
                with torch.no_grad():
                    snapshots.append(net(x[n:])+mean)
            if epoch < max(EPOCHS):
                net.train()
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(net(x[:n]),residual)
                loss.backward()
                opt.step()
        results.append(torch.stack(snapshots))
    return profiles(torch.stack(results).mean(dim=0).double())


def predict(block, x, truth, defined):
    fit = torch.tensor(block["train"], device=truth.device)
    fit = fit[defined[fit]]
    query = torch.tensor(block["query"], device=truth.device)
    assert not torch.isin(query,fit).any().item()
    grams, pcs = zip(*(gram_and_pcs(matrix,fit,query) for matrix in x))
    targets = truth[fit]
    result = torch.cat([kernels(grams,targets), neural(pcs,targets)],dim=0)
    assert torch.isfinite(result).all().item()
    torch.testing.assert_close(result.square().sum(-1), torch.ones_like(result[:,:,0]),atol=1e-6,rtol=0)
    return query,result


def main(source, dest, device):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not __debug__:
        raise RuntimeError("Run without -O for all roster checks")
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device=="cuda":
        assert torch.cuda.is_available(), "CUDA required"
    dest.mkdir(exist_ok=True,parents=True)
    with np.load(source,allow_pickle=False) as payload:
        genes, states = payload["genes"], payload["states"]
        blocks = json.loads(str(payload["splits"]))
        counts = torch.as_tensor(payload["counts"],device=device,dtype=torch.float64)
        x = [torch.as_tensor(payload[v], device=device, dtype=torch.float64) for v in VIEWS]
    assert counts.shape==(909,25) and len(set(genes))==909 and len(set(states))==25
    defined = counts.sum(1)>0
    assert defined.sum().item()==740
    truth = F.normalize(counts,p=1,dim=1).sqrt()
    details = dict(device=torch.cuda.get_device_name() if device=="cuda" else "CPU",torch=str(torch.__version__),
                   cuda=torch.version.cuda, input_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),models=[],seeds=SEEDS)
    print("Device:",details["device"],flush=True)
    all_query, fold_id, outputs = [], [], {key:[] for key in (*VIEWS,"mkl","mlp","mlp_trained")}
    tuning=[]
    assert len(blocks)==5
    for block in blocks:
        train = set(block["train"])
        assert len(block["inner"])==3 and set(block["query"]).isdisjoint(train)
        assert sorted(v for sub in block["inner"] for v in sub["query"])==sorted(train)
        values = []
        for inner in block["inner"]:
            assert set(inner["train"])==train-set(inner["query"])
            q,pred = predict(inner,x,truth,defined)
            keep = defined[q]
            values.append((pred[:,keep]*truth[q[keep]]).sum(-1))
        scores = torch.cat(values,dim=1).mean(dim=1).cpu().numpy()
        tuning.append(scores)
        best = {}
        for j,name in enumerate(VIEWS):
            options = [k for k,(_,w) in enumerate(GRID) if w[j]==1.]
            best[name] = max(options,key=lambda k:scores[k])
        best["mkl"] = int(scores[:len(GRID)].argmax())
        best["mlp"] = len(GRID)+int(scores[len(GRID):].argmax())
        # Sensitivity check when selection must choose a trained network.
        best["mlp_trained"] = len(GRID)+1+int(scores[len(GRID)+1:].argmax())
        q,pred = predict(block,x,truth,defined)
        all_query.extend(q.cpu().tolist())
        fold_id.extend([block["fold"]]*len(q))
        chosen = dict(fold=block["fold"],n_train=sum(bool(v) for v in defined[block["train"]].tolist()),
                      n_query=len(q))
        for key,index in best.items():
            outputs[key].append(pred[index].square().cpu().numpy())
            config = (dict(penalty=GRID[index][0],weights=GRID[index][1]) if not key.startswith("mlp")
                      else dict(epochs=EPOCHS[index-len(GRID)]))
            chosen[key] = {**config,"inner_similarity":float(scores[index])}
        details["models"].append(chosen)
        print("Fold",block["fold"],chosen["n_train"],"train",chosen["n_query"],"queries",
              "MLP",chosen["mlp"]["epochs"],"epochs",round(time.monotonic()-start,2),"s",flush=True)
    assert len(all_query)==len(set(all_query))==163
    np.savez_compressed(dest/"predictions.npz",genes=genes[all_query],states=states,fold=np.array(fold_id),
                        **{key:np.vstack(parts) for key,parts in outputs.items()})
    details.update(seconds=round(time.monotonic()-start,3),kernel_grid=GRID,epochs=EPOCHS,
                   inner_scores=np.array(tuning).tolist(),
                   peak_gpu_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else 0,
                   output_sha256=hashlib.sha256((dest/"predictions.npz").read_bytes()).hexdigest())
    (dest/"fit.json").write_text(json.dumps(details, indent=2)+"\n")
    print("Finished",details["seconds"],"seconds",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args = parser.parse_args()
    main(args.source,args.dest,args.device)
