"""Primary response transfer and rescue-only fits on the same development queries.

See TRANSFER_PLAN.md. No inferred decision is passed to the release system.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import KFold, LeaveOneGroupOut, StratifiedKFold
from threadpoolctl import threadpool_limits

from final_project.gcp_nextgen.dev_benchmarks import topk_hits
from final_project.gcp_nextgen.regime_b_baselines import GRID, krr_grid
from final_project.rebuilt_paper.analysis.ap_metrics import ci, weighted_ap, weights
from final_project.rebuilt_paper.analysis.matched_refit import validate_split
from .cohort import GCP, SAVED, checked, counts, identities, save
from .ranking import family_ridge, prefix
from .relatedness import all_features
from .selection import FILES, STAGE4, MKL, rescue

MODELS = ("primary_family", "primary_KRR", "primary_MKL", "primary_prefix",
          "rescue_prefix", "rescue_family", "rescue_KRR", "rescue_nested")


def inner_splits(y, family, grouped, seed):
    """Partition only outer-training rescue genes. All input indices are local."""
    if len(np.unique(y)) != 2 or not np.isin(y, [0,1]).all():
        raise ValueError("Two classes required in outer training")
    if grouped:
        if len(set(family)) < 2:
            raise ValueError("Too few families for inner validation")
        return LeaveOneGroupOut().split(y, y, family)
    cls = KFold if np.min(np.bincount(y.astype(int))) < 3 else StratifiedKFold
    return cls(3, random_state=seed, shuffle=True).split(y, y)


def candidates(names, family, views, fit, q, y_fit):
    """Predict from a supplied fit vector. Other rows of the target stay unavailable."""
    y = np.full((len(names),1), np.nan)
    y[fit,0] = y_fit
    p, overall = prefix(names,fit,q,y)
    f, intercept = family_ridge(family,fit,q,y)
    k = krr_grid(views,y,fit,q)[:,:,0].T
    pred = np.column_stack([p,f,k])
    offsets = np.r_[overall,intercept,np.repeat(overall,len(GRID))]
    if not np.isfinite(pred).all() or not np.isfinite(offsets).all():
        raise ValueError("Incomplete prediction block")
    return pred, offsets


def nested(names, family, views, train, query, y_train, grouped, seed):
    train, query, y_train = map(np.asarray, (train, query, y_train))
    if (train.ndim != 1 or query.ndim != 1 or train.dtype.kind not in "iu"
            or query.dtype.kind not in "iu" or y_train.shape != train.shape
            or len(set(names)) != len(names) or len(family) != len(names)
            or not views or any(len(x) != len(names) for x in views)):
        raise ValueError("Invalid outer roles")
    validate_split(train, query, len(names))
    if grouped and set(family[train]) & set(family[query]):
        raise ValueError("Outer rescue family overlap")
    inner = np.full((len(train), 2+len(GRID)),np.nan)
    assignments = np.full(len(train),-1)
    for k,(a,b) in enumerate(inner_splits(y_train,family[train],grouped,seed)):
        if (np.intersect1d(a,b).size or (assignments[b] != -1).any()
                or grouped and set(family[train[a]]) & set(family[train[b]])):
            raise ValueError("Non-disjoint inner roles")
        inner[b], _ = candidates(names,family,views,train[a],train[b],y_train[a])
        assignments[b] = k
    if (assignments < 0).any() or not np.isfinite(inner).all():
        raise ValueError("Incomplete inner cross-validation")
    scores = [ap(y_train,col) for col in inner.T]
    # All degrees and penalties compete only on out-of-fold training scores.
    best = min(range(len(GRID)),key=lambda j:(-scores[j+2],-GRID[j][1],GRID[j][0]))
    picked = [0, 1, best+2]
    winner = max(picked,key=lambda i:scores[i])
    pred, offsets = candidates(names,family,views,train,query,y_train)
    labels = ["prefix","family",*[f"krr_{d}_{l}" for d,l in GRID]]
    audit = pd.DataFrame(dict(method=labels,inner_ap=scores,selected_kernel=np.arange(len(labels))==best+2,
                              selected_pipeline=np.arange(len(labels))==winner))
    return pred[:,picked+[winner]],offsets[picked+[winner]],audit,assignments


def forecast(pilot=False):
    primary, quarantine, registry = identities("primary")
    rescue_ids,_,_ = identities("rescue")
    names = np.union1d(primary,rescue_ids)
    index = pd.Index(names)
    views = [x.astype(float) for x in all_features(names).values()]
    family = np.array([";".join(registry["dbd_families"][g]) or "Unknown" for g in names])
    _, primary_counts = counts(primary,quarantine)
    y0 = np.full((len(names),1),np.nan)
    y0[index.get_indexer(primary),0] = primary_counts[:,6]/primary_counts.sum(1)
    labels,_,_,_ = rescue()
    source = checked(GCP/"regime_folds.json.gz",
                     "e98358049b0a9287d29fa773864e91cb0699486aac66b1c4862dd67c6b82b9fd")
    protocols = json.loads(gzip.decompress(source.read_bytes()))["protocols"]
    b = pd.read_csv(checked(SAVED/"regime_b_baseline_oof.csv.gz",
        "c25e52c479ce89988e3220ce0f1f95bbd7489a779306ca0ecb124b60098964fe"),float_precision="round_trip")
    later = pd.read_csv(checked(GCP/STAGE4,FILES[STAGE4]),float_precision="round_trip")
    results, details, roles = [],[],[]
    for panel in ("a_rescue","b_rescue"):
        grouped = panel=="b_rescue"
        roster = set(g for g in rescue_ids if not grouped or len(registry["dbd_families"][g])==1)
        for row in protocols[panel]:
            fold = row["fold"]
            query = np.asarray(row["query"])
            p, t, q = (index.get_indexer(row[k]) for k in ("fit_primary","fit_rescue","query"))
            if (min(np.r_[p,t,q])<0 or not (set(names[p]) <= set(primary))
                    or np.intersect1d(q,p).size or set(query) | set(names[t]) != roster
                    or len(set(names[p])) != len(p) or grouped and set(family[q]) & set(family[p])):
                raise ValueError("Invalid training roster")
            block = labels.loc[query]
            if grouped:
                z = b[(b.benchmark==panel)&(b.fold==fold)].pivot(index="gene", columns="model", values="pred6")
                if set(z.index)!=set(query):
                    raise ValueError("Incorrect family reference")
                base = z.loc[query]
            else:
                base = block
                if not block.fold.eq(fold).all():
                    raise ValueError("Archived A fold changed")
            z = later[(later.benchmark==panel)&(later.fold==fold)&(later.model==MKL)]
            if set(z.gene)!=set(query) or not z.gene.is_unique:
                raise ValueError("Incorrect historical score roster")
            # Never use prospective responses as function inputs.
            y_train = labels.loc[names[t],"c6_hit"].to_numpy(int)
            forecasts, offsets, grid, inner = nested(names,family,views,t,q,y_train,grouped,483+fold)
            symbol, mean = prefix(names,p,q,y0)
            anchor = z.set_index("gene").loc[query,"pred6"].to_numpy()
            archived = base[["family_ridge_b0","krr_3mod_b0"]].to_numpy()
            scores = np.column_stack([archived, anchor, symbol, forecasts])
            # Margin sensitivity applies only to new fits. Historic scores stay raw.
            adjusted = np.column_stack([archived, anchor, symbol-mean, forecasts-offsets])
            grid = grid.assign(panel=panel, fold=fold, train_primary=len(p), train_rescue=len(t))
            details.append(grid)
            roles.append(pd.DataFrame(dict(panel=panel,fold=fold,gene=names[t],inner=inner)))
            for pooling,x in (("raw",scores),("new_margins",adjusted)):
                frame = pd.DataFrame(x, columns=MODELS)
                results.append(frame.assign(gene=query,panel=panel,fold=fold,pooling=pooling,family=family[q]))
            if pilot:
                break
    forecasts = pd.concat(results)
    if forecasts.duplicated(["panel","gene","pooling"]).any():
        raise ValueError("A gene was predicted twice")
    forecasts["hit"] = labels.loc[forecasts.gene,"c6_hit"].to_numpy()
    return forecasts,pd.concat(details),pd.concat(roles)


def summarize(frame):
    single = set(frame.loc[frame.panel=="b_rescue","gene"])
    records, influence = [],[]
    for (name,pooling), z in frame.groupby(["panel","pooling"]):
        z = z.sort_values("gene")
        panels = [(name,z)]
        if name=="a_rescue":
            panels.append(("a_on_b",z[z.gene.isin(single)]))
        for panel,data in panels:
            y = data.hit.to_numpy(int)
            blocks = np.array(["singleton_"+g if f=="Unknown" or ";" in f else f
                               for f,g in zip(data.family,data.gene)])
            if len(data)!=(163 if panel=="a_rescue" else 141) or len(set(y))!=2:
                raise ValueError("Incomplete common panel")
            for unit,ids in (("gene",data.gene),("family",blocks)):
                w = weights(ids,integer=True)
                w = w[((w@y)>0)&((w@y)<w.sum(1))]
                base = weighted_ap(y,data.primary_KRR,w)
                for model in MODELS:
                    v = data[model].to_numpy()
                    delta = weighted_ap(y,v,w)-base
                    low,high = ci(delta)
                    records.append(dict(panel=panel,pooling=pooling,model=model,genes=len(y),hits=y.sum(),
                        AP=ap(y,v),top20=topk_hits(y,v),gain=ap(y,v)-ap(y,data.primary_KRR),unit=unit,
                        blocks=len(set(ids)),valid=len(w),low=low,high=high))
            for family in sorted(set(blocks[y==1])):
                keep = blocks!=family
                influence.append(dict(panel=panel,pooling=pooling,excluded=family,genes=keep.sum(),hits=y[keep].sum(),
                    **{m:ap(y[keep],data[m].to_numpy()[keep]) for m in MODELS}))
    return pd.DataFrame(records),pd.DataFrame(influence)


def run(out,pilot=False):
    predictions,grid,roles = forecast(pilot)
    save(predictions,out,"transfer_scores.csv.gz")
    save(grid,out,"transfer_choices.csv")
    save(roles,out,"transfer_splits.csv.gz")
    if not pilot:
        scores,remove = summarize(predictions)
        save(scores,out,"transfer_summary.csv")
        save(remove,out,"transfer_influence.csv")
        print(scores.query("pooling=='raw' and unit=='family'").round(4).to_string(index=False))
    else:
        print("Checked the first development fold of each transfer design")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output / "pilot" if args.pilot else args.output, args.pilot)
