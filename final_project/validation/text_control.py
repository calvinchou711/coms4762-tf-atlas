"""Audit published text provenance and evaluate exploratory word controls.

The optional source step reads a checksum-locked GenePT archive and HGNC
release. Saved development token IDs are sufficient for all CPU fits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from analysis.verify_genept_primary import NumpyDataUnpickler
from final_project.gcp_nextgen.hgnc_identity import RELEASE, RELEASE_SHA256
from .cohort import HERE, RESULTS, ROOT, checked, identities, load, save, save_json
from .ranking import score
from .relatedness import source_data

RAW = ROOT / "data/raw"
TOKENS = HERE / "inputs/text_tokens.csv.gz"
ARCHIVE = "6193575dcbd7bbf214c8ca3eb518cb3d13272443f98ecd6c26402411a7ca745e"
FAMILY = re.compile(
    r"\b(?:homeo\w*|basic\s+helix[- ]loop[- ]helix|helix[- ]loop[- ]helix|bhlh\w*|"
    r"zinc[- ]finger\w*|c2h2|znf\w*|paired[- ]box|pax\w*|nuclear receptor\w*|"
    r"forkhead\w*|leucine zipper\w*|bzip\w*|sox\w*|t[- ]box|hmg\w*|pou\w*|"
    r"family|subfamily|domain\w*|paralog\w*|ortholog\w*|homolog\w*)\b", re.I)
# Exact whole-word search recovered from the original specialist program.
SPECIALIST = re.compile(
    r"\b(differentiation|differentiate|embryonic|neural|neuronal|neurogenesis|mesoderm|"
    r"endoderm|ectoderm|pluripoten|stem cell|lineage|myogenesis|erythropoiesis)\b", re.I)
DEVELOPMENT = re.compile(
    r"\w*(?:differentiation|embryo|lineage|mesoderm|neural|neurogen|myogen|"
    r"endoderm|ectoderm|pluripoten|stem cell)\w*", re.I)
MASKS = ("full", "no_symbol", "no_family", "no_development")


def masked(text, symbol):
    opening = "Gene Symbol " + symbol
    if not text.startswith(opening) or text[len(opening):][:1].isalnum():
        raise ValueError(f"Unexpected summary header for {symbol}")
    no_symbol = re.sub(r"\b" + re.escape(symbol) + r"\b", " ", text[len(opening):], flags=re.I)
    no_family = FAMILY.sub(" ", no_symbol)
    return text, no_symbol, no_family, DEVELOPMENT.sub(" ", no_family)


def provenance(hgnc, release, out, tokens):
    symbols = pd.read_csv(checked(hgnc, RELEASE_SHA256), sep="\t", low_memory=False,
                          keep_default_na=False).set_index("symbol")
    meta = source_data()
    with zipfile.ZipFile(checked(release, ARCHIVE)) as archive:
        desc = json.loads(archive.read("GenePT_emebdding_v2/NCBI_UniProt_summary_of_genes.json"))
        with archive.open("GenePT_emebdding_v2/GenePT_gene_protein_embedding_model_3_text.pickle.") as f:
            original = NumpyDataUnpickler(f).load()
    if len(original) != 133736:
        raise ValueError("Unexpected GenePT release")
    raw = {}
    processed = {}
    for kind, digest in [("esm2", "b44194735ff771088c27eeeb01e820ff2cdcf08026e031fb6254b34725e190af"),
                         ("genept", "362717236afc5f5cfe2e57389ff1946e3fedbbf54b10428ab08ea3db8680987c")]:
        raw[kind] = set(json.loads(checked(RAW / f"{kind}_genes.json", digest).read_text()))
        with np.load(ROOT / f"data/processed/{kind}_embeddings.npz", allow_pickle=False) as z:
            processed[kind] = set(z["genes"])
            if kind == "genept":
                for key, row in zip(z["genes"], z["embeddings"]):
                    np.testing.assert_array_equal(row, np.asarray(original[key], dtype=np.float32))
    equal = {}
    for a, b in (("T", "TBXT"), ("ARNTL2", "BMAL2"), ("TAZ", "WWTR1")):
        equal[a + "=" + b] = bool(np.array_equal(original[a], original[b]))
    if not equal["ARNTL2=BMAL2"]:
        raise ValueError("Text alias is no longer an exact duplicate")
    dev, _, manifest = identities("rescue")
    eligible = pd.read_csv(ROOT / "results/enrichment_fdr.csv", usecols=["gene"])
    omitted = set(eligible.gene) - set(dev) - set(manifest["holdouts"]["initial_rescue"]) - set(
        manifest["holdouts"]["low_rescue"])
    if omitted != {"T", "TAZ", "ARNTL", "CTCFL", "ZNF286B"}:
        raise ValueError("Rescue coverage changed")
    rows = []
    for key in sorted(omitted | {"ARNTL2", "BMAL2", "WWTR1", "TBXT", "TAFAZZIN", "BMAL1"}):
        approved = {"ARNTL": "BMAL1", "ARNTL2": "BMAL2", "T": "TBXT", "TAZ": "TAFAZZIN"}.get(key, key)
        h = symbols.loc[approved]
        if key != approved and key not in h.prev_symbol.split("|"):
            raise ValueError(f"Missing HGNC previous symbol {key}")
        transcripts = {s.split(".")[0] for v in meta.loc[meta.gene_symbol == key, "refseq_and_gencode_id"]
                       for s in v.split(",")}
        overlap = sorted(set(h.refseq_accession.split("|")) & transcripts)
        if key != approved and not overlap:
            raise ValueError("No RefSeq support for legacy symbol")
        rows.append(dict(symbol=key, excluded=key in omitted, approved=approved, id=h.hgnc_id,
                         matching_refseq="|".join(overlap), archive_key=key in original,
                         exact_summary=key in desc, mirror_genept=key in raw["genept"],
                         mirror_esm2=key in raw["esm2"], processed_genept=key in processed["genept"],
                         processed_esm2=key in processed["esm2"]))
    save(pd.DataFrame(rows), out, "feature_keys.csv")
    data = load()
    docs = []
    labels = []
    for gene in data.genes:
        key = "BMAL2" if gene == "ARNTL2" else gene
        texts = masked(desc[key], key)
        labels.append(dict(gene=gene, exact=gene in desc, family=bool(FAMILY.search(texts[0])),
                           specialist=bool(SPECIALIST.search(texts[0])),
                           developmental=bool(DEVELOPMENT.search(texts[0]))))
        # Store stable word IDs, not passages or a fitted global dictionary.
        reduced = {}
        for mask, text in zip(MASKS, texts):
            words = re.findall(r"(?u)\b\w\w+\b", text.lower())
            reduced[mask] = " ".join(hashlib.sha256(w.encode()).hexdigest()[:32] for w in words)
        docs.append(dict(gene=gene, **reduced))
    save(pd.DataFrame(docs), tokens.parent, tokens.name)
    flags = pd.DataFrame(labels)
    hit = (data.primary[:, 6:8] / data.primary.sum(1, keepdims=True) >= 0.1).any(1)
    check = {"source": "https://doi.org/10.5281/zenodo.10833191", "sha256": ARCHIVE,
             "hgnc": RELEASE, "hgnc_sha256": RELEASE_SHA256, "identical_vectors": equal,
             "verified_processed_vectors": len(processed["genept"]),
             "exact_header_matches": int(flags.exact.sum()),
             "tokens_sha256": hashlib.sha256(tokens.read_bytes()).hexdigest()}
    for tag, ix in [("exact_keys", flags.exact), ("including_verified_alias", np.ones(len(hit), bool))]:
        counts = [[int((ix & (hit == h) & (flags.developmental == d)).sum())
                   for d in (True, False)] for h in (True, False)]
        original_counts = [[int((ix & (hit == h) & (flags.specialist == d)).sum())
                            for d in (True, False)] for h in (True, False)]
        check[tag] = {"specialist_whole_word_counts": original_counts,
                      "specialist_descriptive_two_sided_fisher_p": fisher_exact(original_counts).pvalue,
                      "rows": int(sum(ix)), "family_terms": int((ix & flags.family).sum()),
                      "developmental_term_table_hits_nonhits_by_present_absent": counts,
                      "descriptive_two_sided_fisher_p": fisher_exact(counts).pvalue}
    save(flags, out, "text_flags.csv")
    save_json(check, out, "text_provenance.json")
    print(check, flush=True)


def word_prediction(docs, y_train, train, query):
    vectorizer = TfidfVectorizer(sublinear_tf=True, min_df=2)
    x = vectorizer.fit_transform(docs[train])
    z = vectorizer.transform(docs[query])
    model = Ridge(alpha=1.0, solver="lsqr", tol=1e-9).fit(x, y_train)
    return model.predict(z), x.shape[1]


def run(out, tokens):
    expected = json.loads((out / "text_provenance.json" if (out / "text_provenance.json").exists()
                           else RESULTS / "text_provenance.json").read_text())
    docs = pd.read_csv(checked(tokens, expected["tokens_sha256"]), keep_default_na=False)
    data = load()
    np.testing.assert_array_equal(docs.gene, data.genes)
    y = data.primary[:, 6:8] / data.primary.sum(1, keepdims=True)
    rows, predictions = [], []
    for (protocol, r), folds in data.folds.items():
        for mask in MASKS:
            pred = np.empty_like(y)
            dimensions = []
            for k in range(5):
                tr, q = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
                pred[q], size = word_prediction(docs[mask].to_numpy(), y[tr], tr, q)
                dimensions.append(size)
            meta = dict(protocol=protocol, repeat=int(r), mask=mask)
            rows.append(dict(**meta, min_terms=min(dimensions), max_terms=max(dimensions),
                             **score(y, pred)))
            predictions.append(pd.DataFrame(dict(**meta, gene=data.genes, fold=folds,
                                                 pred6=pred[:, 0], pred7=pred[:, 1])))
    frame = pd.DataFrame(rows)
    save(frame, out, "text_ranking.csv")
    save(pd.concat(predictions), out, "text_scores.csv.gz")
    print(frame.groupby(["mask", "protocol"]).macro_ap.mean().unstack().round(5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reproduced"), help="New results directory")
    parser.add_argument("--tokens", type=Path, help="Token table, regenerated with --hgnc")
    parser.add_argument("--hgnc", type=Path, help="Regenerate token IDs using the pinned HGNC archive")
    parser.add_argument("--release", type=Path, default=RAW / "genept_original_v2.zip")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.hgnc is not None:
            args.tokens = args.tokens or (args.output / TOKENS.name)
            provenance(args.hgnc, args.release, args.output, args.tokens)
        run(args.output, args.tokens or TOKENS)
