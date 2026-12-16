"""Sensitivity to incomplete domain membership and global sequence similarity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from threadpoolctl import threadpool_limits

from .cohort import ROOT, SAVED, checked, context, counts, identities, save, save_json
from .ranking import fit_kernel, score, weighted_fit

SOURCE = ROOT / "results/feature_research/sources"
META = SOURCE / "tf_atlas_morf_isoform_manifest.json"


def source_data():
    metadata = pd.DataFrame(json.loads(checked(
        META, "f2aa5e015c8967a73583547d8e6cffe1cf7847c92cfb5aa8ac943109739390c4").read_text()))
    return metadata.loc[~metadata.is_control].set_index("name", verify_integrity=True)


def protein_edges(genes, manifest, meta):
    """Max similarity over assayed products, with no outcome or label in the metric."""
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    seq = json.loads(checked(SOURCE / "tf_atlas_morf_isoform_protein_sequences.json",
                             "75d724d97145bf364bdf3f74e11737c418f3f3f6d600ea5b14d9becafd694499").read_text())
    ids, strings = [], []
    for i, g in enumerate(genes):
        constructs = manifest["assayed_constructs"][g]
        if not constructs or not meta.loc[constructs, "gene_symbol"].eq(g).all():
            raise ValueError("Missing or discordant protein identifier")
        strings.extend(seq[key] for key in meta.loc[constructs, "isoform_embedding_id"])
        ids.extend([i] * len(constructs))
    # Keep global maxima for all pairs, including distant pairs for diagnostics.
    similarity = process.cdist(strings, strings, scorer=Levenshtein.normalized_similarity,
                               workers=4, dtype=np.float64)
    edges = np.zeros((len(genes), len(genes)))
    ids = np.asarray(ids)
    np.maximum.at(edges, (ids[:, None], ids[None, :]), similarity)
    np.fill_diagonal(edges, 0)
    if not np.allclose(edges, edges.T) or not np.isfinite(edges).all():
        raise ValueError("Invalid sequence similarity")
    return edges


def all_features(genes):
    archives = json.loads(checked(SAVED / "feature_hashes.json",
        "52dbadbcb7cbfdaec9c5c909d6832c9f02731dc2b26624add58336f391059eac").read_text())
    views = {}
    for rel, digest in archives.items():
        field = "esmc" if "extra_features" in rel else Path(rel).stem.split("_")[0]
        with np.load(checked(ROOT / rel, digest), allow_pickle=False) as z:
            index = pd.Index(z["genes"])
            positions = index.get_indexer(genes)
            if (positions < 0).any() or not index.is_unique:
                raise ValueError(f"Incomplete or duplicate feature keys in {field}")
            views[field] = z["esmc" if field == "esmc" else "embeddings"][positions]
    if set(views) != {"esm2", "genept", "esmc"}:
        raise ValueError("Unexpected feature set")
    return views


def split_components(adjacency, k=5):
    if (adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]
            or not np.array_equal(adjacency, adjacency.T)):
        raise ValueError("Expected an undirected graph")
    n, component = connected_components(adjacency, directed=False)
    if n < k:
        raise ValueError("Too few independent components")
    sizes = np.bincount(component)
    fold_sizes = np.zeros(k, int)
    folds = np.full(len(component), -1)
    for i in np.argsort(-sizes, kind="stable"):
        f = np.argmin(fold_sizes)
        folds[component == i] = f
        fold_sizes[f] += sizes[i]
    if (folds < 0).any() or (adjacency & (folds[:, None] != folds)).any():
        raise ValueError("An edge crosses folds")
    return component, folds


def compare(adjacency, genes, views, y, design, cache, rows, scores, splits):
    components, folds = split_components(adjacency)
    sizes = np.bincount(folds)
    meta = dict(design=design, genes=len(genes), components=len(set(components)),
                max_component=np.bincount(components).max(), fold_sizes=",".join(map(str, sizes)))
    for seed in (None, 742, 1742, 2742):
        method = "components" if seed is None else "random"
        allocation = folds if seed is None else np.random.default_rng(seed).permutation(folds)
        pred = np.empty_like(y)
        for k in range(5):
            q, tr = np.flatnonzero(allocation == k), np.flatnonzero(allocation != k)
            key = tuple(q)
            if key not in cache:
                gram = fit_kernel(views, tr, q)
                cache[key] = weighted_fit(gram, y[tr], np.ones(len(tr)))[0]
            pred[q] = cache[key]
        tag = dict(design=design, genes=len(genes), method=method, seed=seed or 0)
        rows.append(dict(**meta, method=method, seed=seed or 0, **score(y, pred)))
        scores.append(pd.DataFrame(dict(**tag, gene=genes, component=components, fold=allocation,
                                        pred6=pred[:, 0], pred7=pred[:, 1])))
    splits.append(pd.DataFrame(dict(gene=genes, design=design, genes=len(genes),
                                    component=components, fold=folds)))


def main(out, pilot=False):
    genes, quarantine, manifest = identities("primary")
    _, primary = counts(genes, quarantine)
    y = primary[:, 6:8] / primary.sum(1, keepdims=True)
    domains = [set(manifest["dbd_families"][g]) for g in genes]
    n = np.array([len(d) for d in domains])
    if not np.array_equal(genes[n == 1], manifest["development"]["family"]):
        raise ValueError("Family split definition changed")
    meta = source_data()
    if pilot:
        subset = genes[:20]
        print("Pilot similarity matrix", protein_edges(subset, manifest, meta).shape)
        return
    edges = protein_edges(genes, manifest, meta)
    label = np.array([[bool(a & b) for b in domains] for a in domains])
    views = all_features(genes)
    v = views["esmc"].astype(float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    cosine = v @ v.T
    np.fill_diagonal(cosine, -np.inf)
    single = np.flatnonzero(n == 1)
    neighbor = single[cosine[np.ix_(single, single)].argmax(axis=1)]
    other = ~label[single, neighbor]
    standardized = (views["esmc"].astype(float) - views["esmc"][single].mean(0, dtype=float))
    standardized /= np.maximum(views["esmc"][single].std(0, dtype=float), 1e-8)
    standardized /= np.linalg.norm(standardized, axis=1, keepdims=True)
    std_cosine = standardized @ standardized.T
    np.fill_diagonal(std_cosine, -np.inf)
    nn = single[std_cosine[np.ix_(single, single)].argmax(axis=1)]
    a, b = np.flatnonzero(np.isin(genes, ["PAX2", "PAX5"]))
    stats = dict(genes=len(genes), nearest_different=int(other.sum()),
                 nearest_different_standardized=int((~label[single, nn]).sum()),
                 max_cross_cosine=cosine[single, neighbor][other].max(),
                 pairs=dict(genes=genes[[a, b]].tolist(), edit_similarity=edges[a, b],
                            cosine=cosine[a, b], standardized_cosine=std_cosine[a, b], fraction7=y[[a, b], 1].tolist()))
    assignments = pd.read_csv(checked(SAVED / "construct_sets.csv",
                                      "866685b6d20e88b8176300abb2662e8e573306d278f617b94738b42e9b2e5139"),
                              index_col=0, keep_default_na=False)
    # Only identifiers, never response-weighted or filtered feature aggregation.
    for name, ix in [("primary", genes), ("single_family", genes[n == 1])]:
        absent, missing_primary = {}, {}
        for g, z in meta[meta.gene_symbol.isin(ix)].groupby("gene_symbol"):
            primary_set = {s.split("-")[0] for s in assignments.loc[g, "0"].split("|") if s}
            missing_primary[g] = len(set(z.index) - primary_set)
            absent[g] = len(set(z.index) - set(manifest["assayed_constructs"][g]))
        stats[name] = dict(absent=sum(absent.values()), affected=sum(a > 0 for a in absent.values()),
                           absent_primary=sum(missing_primary.values()),
                           affected_primary=sum(a > 0 for a in missing_primary.values()))
    identifiers = context()
    observed = set(identifiers["observed"])
    common = meta[meta.gene_symbol.isin(identifiers["common"])]
    stats["library"] = dict(products=len(meta), absent=len(set(meta.index) - observed),
                            common_products=len(common), common_absent=len(set(common.index) - observed))
    for key, keep in [("unresolved", n == 0), ("single", n == 1), ("multi", n > 1)]:
        stats[key] = dict(genes=int(sum(keep)), hits=(y[keep] >= .10).sum(0).tolist())
    save_json(stats, out, "relatedness.json")
    print(stats, flush=True)
    i, j = np.where(np.triu(edges >= 0.3, k=1))
    save(pd.DataFrame(dict(gene=genes[i], other=genes[j], similarity=edges[i, j],
                           common_domain=label[i, j])), out, "sequence_edges.csv")
    save(pd.DataFrame(dict(gene=genes[single], neighbor=genes[neighbor], other_family=other,
                           cosine=cosine[single, neighbor], edit_similarity=edges[single, neighbor],
                           standardized_neighbor=genes[nn], standardized_cosine=std_cosine[single, nn],
                           standardized_other=~label[single, nn])),
         out, "esmc_neighbors.csv")
    rows, scores, parts = [], [], []
    for keep in [n == 1, n > 0, n >= 0]:
        cache = {}
        fields = [v[keep] for v in views.values()]
        for name, matrix in [("domain", label), ("edit30", edges >= 0.3), ("edit50", edges >= 0.5),
                             ("edit80", edges >= 0.8), ("union30", label | (edges >= 0.3)), ("union50", label | (edges >= 0.5)),
                             ("union80", label | (edges >= 0.8))]:
            compare(matrix[np.ix_(keep, keep)], genes[keep], fields, y[keep], name, cache,
                    rows, scores, parts)
    df = pd.DataFrame(rows)
    save(df, out, "component_ranking.csv")
    save(pd.concat(scores), out, "component_scores.csv.gz")
    save(pd.concat(parts), out, "components.csv.gz")
    print(df.groupby(["genes", "design", "components", "max_component", "method"]).macro_ap.mean().unstack())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        main(args.output, args.pilot)
