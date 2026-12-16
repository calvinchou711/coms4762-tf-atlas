"""Check sensitivity to the training matches using fixed models and common pairs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from final_project.rebuilt_paper.analysis import matched_refit as m
from final_project.rebuilt_paper.analysis.score_exchange import hierarchical
from .cohort import checked, load, save
from .ranking import fit_kernel, prefix, weighted_fit


def match_options(x, lab, rel, others, rep, fold):
    """Vary assignment costs. Keep each relative's joint hit stratum fixed."""
    base = m.match(x, lab, rel, others)
    if base is None:
        return
    alt, actual = base
    yield "minimum",alt,actual
    cost = cdist(x[rel],x[others],metric="sqeuclidean")
    for seed in (4762,4763):
        rng = np.random.default_rng([seed,rep,fold,*rel])
        perturbed = cost + rng.uniform(0,.25,cost.shape)
        perturbed[lab[rel,None]!=lab[others]] = np.inf
        i,j = linear_sum_assignment(perturbed)
        np.testing.assert_array_equal(i,np.arange(len(rel)))
        np.testing.assert_array_equal(lab[rel],lab[others[j]])
        if cost[i,j].sum() < actual.sum()-1e-9:
            raise ValueError("A perturbation improved the minimum-cost assignment")
        yield f"seed_{seed}",others[j],cost[i,j]


def estimates(data, train, q):
    gram = fit_kernel(data.X,train,q)
    scores,_ = weighted_fit(gram,data.y[train],np.ones(len(train)))
    symbols,_ = prefix(data.genes,train,q,data.y)
    return {"kernel":scores,"prefix":symbols}


def predict(data, pilot):
    predictions, balance, available = [],[],[]
    genes, y, family = data.genes, data.y, data.fam
    for rep,rows in data.d.groupby("repeat"):
        folds = rows.set_index("gene").loc[genes,"fold"].to_numpy()
        for fold in range(5):
            train,query = np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
            x = m.standardize(data.cov,train)
            for f in sorted(set(family[query])):
                q = query[family[query]==f]
                rel = train[family[train]==f]
                other = train[family[train]!=f]
                meta = dict(repeat=rep,fold=fold,family=f)
                status = "single_query" if len(q)<2 else "no_training_relative" if not len(rel) else "eligible"
                options = list(match_options(x,data.lab,rel,other,int(rep),fold)) if status=="eligible" else []
                if status=="eligible" and not options:
                    status = "stratum_shortage"
                available.extend(dict(**meta,gene=g,queries=len(q),relatives=len(rel),status=status) for g in genes[q])
                if not options:
                    continue
                without = estimates(data,other,q)
                for option,alt,cost in options:
                    keep = np.setdiff1d(train,alt)
                    if len(set(alt))!=len(rel) or len(keep)!=len(other) or f in family[other]:
                        raise ValueError("Invalid exchange")
                    np.testing.assert_array_equal(data.hits[keep].sum(0),data.hits[other].sum(0))
                    with_relatives = estimates(data,keep,q)
                    gap = y[keep].mean(0) - y[other].mean(0)
                    balance.append(dict(**meta,assignment=option,n=len(other),relatives=len(rel),
                        changed=int((alt!=options[0][1]).sum()),new_substitutes=len(set(alt)-set(options[0][1])),
                        cost=cost.sum(),gap6=gap[0],gap7=gap[1],
                        gap_log_depth=data.cov[keep,0].mean()-data.cov[other,0].mean()))
                    for method in with_relatives:
                        for i,g in enumerate(genes[q]):
                            predictions.append(dict(**meta,assignment=option,model=method,gene=g,
                                retain6=with_relatives[method][i,0],retain7=with_relatives[method][i,1],
                                omit6=without[method][i,0],omit7=without[method][i,1]))
            print(f"Repeat {rep}, fold {fold} checked",flush=True)
            if pilot:
                break
        if pilot:
            break
    df = pd.DataFrame(predictions)
    # Replay the original assignment independently before interpreting alternatives.
    ref = pd.read_csv(checked(m.INPUT/"exchange.csv.gz",
        "9d79bcd9b8f84a516dcc056f707eab4a51ec5b0d860e0861d95fcedf39581837"),float_precision="round_trip")
    ref = ref.query("degree==2 and penalty==.2")
    if pilot:
        ref = ref.query("repeat==0 and fold==0")
    keys = ["repeat","fold","family","gene"]
    base = df.query("assignment=='minimum' and model=='kernel'")
    cols = ["retain6","retain7","omit6","omit7"]
    pd.testing.assert_frame_equal(ref.set_index(keys)[cols].sort_index(),base.set_index(keys)[cols].sort_index(),
                                  atol=1e-10,rtol=1e-9)
    return df, pd.DataFrame(balance), pd.DataFrame(available)


def score(data, forecasts, eligibility):
    output, coverage, per_group = [],[],[]
    keys = ["repeat","fold","family"]
    for j in (6,7):
        h = pd.Series(data.hits[:,j-6].astype(bool),index=data.genes)
        cases = eligibility.assign(hit=h.loc[eligibility.gene].to_numpy())
        cases["nonhits"] = cases.queries - cases.groupby(keys).hit.transform("sum")
        cases.loc[cases.status.eq("eligible") & cases.nonhits.eq(0),"status"] = "no_nonhit"
        for gene,sub in cases[cases.hit].groupby("gene"):
            coverage.append(dict(cluster=j,gene=gene,family=sub.family.iloc[0],
                informative=int(sub.status.eq("eligible").sum()),reasons="|".join(sub.status)))
        for (method,assignment),pred in forecasts.groupby(["model","assignment"]):
            frame = pred.assign(hit=h.loc[pred.gene].to_numpy())
            pairs = frame[frame.hit].merge(frame[~frame.hit],on=keys,suffixes=("_H","_N"))
            for col in ("retain","omit"):
                a,b = pairs[f"{col}{j}_H"],pairs[f"{col}{j}_N"]
                pairs[col] = (a>b).astype(float) + .5*(a==b)
            p, hits, families = hierarchical(pairs)
            meta = dict(cluster=j,model=method,assignment=assignment)
            per_group.append(families.reset_index().assign(**meta))
            output.append(dict(**meta,pairs=len(p),hits=len(hits),families=len(families),
                hit_denominator=int(h.sum()),family_denominator=len(set(data.fam[h.to_numpy()])),
                **{key+"_"+col:z[col].mean() for key,z in (("pair",p),("hit",hits),("family",families))
                   for col in ("retain","omit")}))
    summary = pd.DataFrame(output)
    for _,z in summary.groupby("cluster"):
        if (z[["pairs","hits","families"]].nunique()!=1).any():
            raise ValueError("Inconsistent comparison scope")
    return summary,pd.DataFrame(coverage),pd.concat(per_group)


def exchange_data():
    """Recreate the matched design from the development-only count projection."""
    d = load()
    folds = d.scores.query("model=='krr_3mod' and protocol=='matched_random'")
    n = d.primary.sum(axis=1)
    y = d.primary[:, 6:8] / n[:, None]
    hits = (y >= .1).astype(int)
    return m.Data(folds, pd.Index(d.genes), y, hits, hits @ np.array([1, 2]), d.families,
                  np.column_stack([np.log(n), np.sqrt(y)]),
                  [d.features[k].astype(float) for k in ("esm2", "genept", "esmc")])


def run(out,pilot=False):
    data = exchange_data()
    forecasts, balance, status = predict(data,pilot)
    save(forecasts,out,"exchange_sensitivity_scores.csv.gz")
    save(balance,out,"exchange_balance.csv")
    save(status,out,"exchange_availability.csv.gz")
    if not pilot:
        result,coverage,families = score(data,forecasts,status)
        save(result,out,"exchange_sensitivity.csv")
        save(coverage,out,"exchange_coverage.csv")
        save(families,out,"exchange_families.csv")
        print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--pilot",action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.output / "pilot" if args.pilot else args.output, args.pilot)
