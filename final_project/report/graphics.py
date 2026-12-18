"""Editable native LaTeX figures and result tables generated from local evidence."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

F = Path(__file__).resolve().parents[1]
RESULTS = F / "validation/results"
ORIGINAL = F.parent / "results"
METHODS = {
    "training_mean": "Training mean", "family_linear": "Family, linear",
    "esm2_linear": "ESM-2, linear", "esm2_mlp": "ESM-2, MLP",
    "genept_linear": "GenePT, linear", "genept_mlp": "GenePT, MLP",
    "combined_linear": "Joint, linear", "combined_mlp": "Joint, MLP",
}
REPEATS = ["matched_random", "family_disjoint"]


class Drawing:
    """Coordinates are bp, measured from the top left on a 480 bp canvas."""
    def __init__(self, name, height):
        self.name, self.h, self.lines = name, height, []

    def rect(self, x, top, width, height, color):
        if width < 0 or min(x, top) < 0 or x + width > 480.01 or top + height > self.h + .01:
            raise ValueError((self.name, x, top, width, height))
        self.lines.append(rf"\rect{{{x:.2f}}}{{{self.h-top-height:.2f}}}{{{width:.2f}}}{{{height:.2f}}}{{{color}}}")

    def text(self, x, y, s, size=10.5, color="ink", align="l", bold=False):
        if bold:
            s = r"\textbf{" + s + "}"
        self.lines.append(rf"\txt{{{x:.2f}}}{{{self.h-y:.2f}}}{{{align}}}{{{size}}}{{{color}}}{{{s}}}")

    def dot(self, x, y, radius, color, square=False):
        if square:
            self.rect(x-radius, y-radius, 2*radius, 2*radius, color)
        else:
            self.lines.append(rf"\put({x:.2f},{self.h-y:.2f}){{\color{{{color}}}\circle*{{{2*radius}}}}}")

    def panel(self, x, y, letter, title):
        self.text(x, y, letter, 12, bold=True)
        self.text(x+15, y, title, 10.9, bold=True)

    def finish(self):
        return (self.name, rf"\expandafter\newcommand\csname figure@{self.name}\endcsname{{%" + "\n" +
                rf"\begingroup\setlength{{\unitlength}}{{1bp}}\begin{{picture}}(480,{self.h})%" +
                "\n" + "%\n".join(self.lines) + "%\n" + r"\end{picture}\endgroup}")


def overview():
    g = Drawing("overview", 131)
    g.panel(0, 9, "A", "Model inputs and output")
    g.panel(154, 9, "B", "Measured day-seven profiles")
    g.panel(338, 9, "C", "Evaluation splits")

    for x, name, encoder in [(0, "Protein", "ESM-2"), (72, "Gene text", "GenePT")]:
        g.rect(x, 23, 63, 33, "pale")
        g.text(x+31.5, 33, name, 10.4, align="c", bold=True)
        g.text(x+31.5, 46, encoder, 10.1, "muted", "c")
        g.rect(x+31.2, 56, .6, 8, "muted")
    g.rect(31.5, 64, 72, .6, "muted")
    g.text(67.5, 73, r"$\downarrow$", 12, "muted", "c")
    g.rect(4, 83, 127, 27, "pale")
    g.text(67.5, 91, "Response model", 10.3, "ink", "c", True)
    g.text(67.5, 103, r"$\hat p_{g0},\ldots,\hat p_{g8}$", 11, "ink", "c")
    g.text(67.5, 123, "Nine cell-state fractions", 10.1, "muted", "c")

    cells = pd.read_csv(F / "validation/inputs/approved_markers.csv.gz")
    primary = cells[cells.batch.eq(0)]
    symbols = ["FERD3L", "MSGN1"]
    colors = ["ink", "green"]
    for i, (symbol, color) in enumerate(zip(symbols, colors)):
        x = 154 + i*82
        g.rect(x, 23, 8, 6, color)
        g.text(x+12, 26, rf"\emph{{{symbol}}}", 10.1)
    g.text(172, 41, r"Cells (\%)", 10.1, "muted")
    g.rect(270, 49, 47, 49, "pale")
    for pct in (0, 20, 40):
        y = 98 - pct * 1.18
        g.text(171, y, str(pct), 10.1, "muted", "r")
        g.rect(176, y, 141, .55, "line" if pct else "muted")
    for i, (symbol, color) in enumerate(zip(symbols, colors)):
        counts = (primary.loc[primary.gene.eq(symbol)].groupby("louvain").cells
                  .sum().reindex(range(9), fill_value=0))
        fractions = counts / counts.sum()
        if not 0 < fractions.max() <= .4:
            raise ValueError(f"Check the scale of the {symbol} example")
        for cluster, fraction in enumerate(fractions):
            if fraction:
                height = 118 * fraction
                g.rect(177+15.6*cluster+i*5.7, 98-height, 5.5, height, color)
    for cluster in range(9):
        g.text(182.5+15.6*cluster, 109, str(cluster), 10.1, "muted", "c")
    g.text(246, 123, "Atlas cluster", 10.1, "muted", "c")

    for y, name, test in [(49, "Gene", {0, 2}), (76, "Family", {0, 1})]:
        g.text(338, y, name)
        for j, family in enumerate("AABBCC"):
            x = 378+16*j+3*(j // 2)
            g.rect(x, y-7, 13.5, 14, "rust" if j in test else "pale")
            g.text(x+6.75, y, f"{family}{j % 2 + 1}", 9.5, "white" if j in test else "ink", "c", True)
    for y, label, color in [(100, "Training gene", "pale"), (116, "Held-out gene", "rust")]:
        g.rect(338, y-4, 8, 8, color)
        g.text(350, y, label, 10.1)
    return g.finish()


def expression():
    df = pd.read_csv(RESULTS / "marker_cpm.csv")
    genes = ["FBN2", "TAGLN", "KRT8", "KRT18", "ZIC1", "SLC1A3"]
    g = Drawing("markers", 131)
    g.text(0, 11, "Cluster", 10.6, bold=True)
    g.text(108, 11, "Cells", 10.6, align="r", bold=True)
    for i, symbol in enumerate(genes):
        x = 124+59.2*i
        g.text(x+28.5, 11, rf"\emph{{{symbol}}}", 10.8, align="c")
        for row, value in enumerate(df[symbol]):
            fraction = value / df[symbol].max()
            g.rect(x, 20+21*row, 57, 19, f"green!{fraction*92:.1f}!white")
            g.text(x+28.5, 29.5+21*row, f"{value:.3g}", 10.6,
                   "white" if fraction > .76 else "ink", "c")
    for row, entry in df.iterrows():
        g.text(0, 29.5+21*row, str(entry.cluster).replace("-", "--"), 10.8)
        g.text(108, 29.5+21*row, f"{entry.cells:,}", 10.6, align="r")

    g.text(124, 117, "Expression relative to marker maximum", 10.1, "muted")
    for i in range(24):
        g.rect(345+4.6*i, 105, 4.6, 6.2, f"green!{92*i/23:.1f}!white")
    g.rect(345, 111.2, 110.4, .5, "muted")
    for x, label in [(345, "0"), (400.2, "50"), (455.4, r"100\%")]:
        g.rect(x, 111.2, .5, 3.5, "muted")
        g.text(x, 122, label, 9.6, "muted", "c")
    return g.finish()


def split_legend(g, y, x=272):
    g.dot(x, y, 3.25, "blue")
    g.text(x+8, y, "Gene holdout", 10, "muted")
    g.dot(x+91, y, 3.1, "rust", square=True)
    g.text(x+99, y, "Family holdout", 10, "muted")


def errors():
    g = Drawing("errors", 157)
    raw = pd.read_csv(RESULTS / "distribution_paired.csv")
    df = raw[(raw.model == "combined_mlp") & (raw.reference == "training_mean")]
    g.panel(150, 10, "A", "All nine clusters")
    g.panel(325, 10, "B", "Clusters 6 to 8")
    g.rect(0, 72, 480, .55, "line")
    for x, metric in [(224, "mae_pp"), (398, "diff_mae_pp")]:
        for tick in [-.10, -.05, 0, .05, .10]:
            xp = x + tick*680
            g.rect(xp, 19, .8 if tick == 0 else .45, 100, "muted" if tick == 0 else "line")
            g.text(xp, 129, "0" if tick == 0 else f"${tick:+.2f}$", 10.1, "muted", "c")
        for row, (screen, scheme) in enumerate((s, t) for s in ["pooled", "primary"] for t in REPEATS):
            v = df[(df.metric == metric) & (df.screen == screen) & (df.protocol == scheme)].iloc[0]
            y = 33+22*row+7*(row>=2)
            color = ["blue", "rust"][row % 2]
            if metric == "mae_pp":
                label = ["Both batches", "Batch~0 only"][row//2]
                unit = ["genes", "families"][row%2]
                g.text(0, y, f"{label}, {unit}", 10.6)
            g.rect(x+v.lower*680, y-.75, (v.upper-v.lower)*680, 1.5, color)
            for end in (v.lower, v.upper):
                g.rect(x+end*680-.5, y-3, 1, 6, color)
            g.dot(x+v.delta*680, y, 3.6, color, bool(row % 2))
    g.text(311, 146, "MLP minus training-mean MAE (percentage points)", 10.2, "muted", "c")
    return g.finish()


def ap_comparison(g, rows, panels, xlim, ticks, axis_label):
    plot_start, plot_width = 150, 216
    last = 38 + 15*(len(rows)-1)
    for tick in ticks:
        x = plot_start + tick/xlim*plot_width
        g.rect(x, 27, .5, last-20, "line")
        g.text(x, last+17, "0" if tick == 0 else f"{tick:.1f}", 10, "muted", "c")
    g.text(plot_start+plot_width/2, last+31, axis_label, 10.2, "muted", "c")
    for x, label, color in [(425, "Gene", "blue"), (479, "Family", "rust")]:
        g.text(x, 23, label, 9.9, color, "r", True)
    for i, (label, values) in enumerate(rows):
        y = 38+15*i
        gene, family = (values[protocol] for protocol in panels)
        if not (0 <= gene <= xlim and 0 <= family <= xlim):
            raise ValueError("AP value outside plot bounds")
        gx = plot_start + gene/xlim*plot_width
        fx = plot_start + family/xlim*plot_width
        g.text(0, y, label, 10.5)
        if gx != fx:
            g.rect(min(gx,fx), y-.6, abs(gx-fx), 1.2, "soft")
        g.dot(gx, y, 3.3, "blue")
        g.dot(fx, y, 3, "rust", square=True)
        g.text(425, y, f"{gene:.3f}", 10.1, "blue", "r")
        g.text(479, y, f"{family:.3f}", 10.1, "rust", "r")


def matched():
    ranks = pd.read_csv(RESULTS / "primary_ranking.csv").query("pooling == 'raw'")
    bridge = pd.read_csv(RESULTS / "bridge.csv").query("pooling == 'raw'")
    reference = json.loads((RESULTS / "primary_reference.json").read_text())
    chance = np.mean(reference["random_order"])
    g = Drawing("matched", 278)

    def headers(y):
        g.text(0, y, "Mean AP", 10.2, "muted", "l", True)
        g.text(425, y, "Gene", 10, "blue", "r", True)
        g.text(479, y, "Family", 10, "rust", "r", True)

    def ap_rows(data, models, y0):
        scores = data.groupby(["model", "protocol"]).macro_ap.mean().unstack()
        height = 14 * len(models)
        for i in range(5):
            x = 150 + i*54
            g.rect(x, y0-7, .5, height, "line")
            g.text(x, y0+height+3, str(i/10) if i else "0", 10, "muted", "c")
        for y in range(y0-7, y0+height-7, 5):
            g.rect(150+chance*540, y, .95, 2.5, "muted")
        for i, (label, model) in enumerate(models):
            y = y0 + 14*i
            gene, family = (scores.loc[model, p] for p in REPEATS)
            if not (0 <= gene <= .4 and 0 <= family <= .4):
                raise ValueError(f"AP value outside plot bounds for {model}")
            gx, fx = 150+540*gene, 150+540*family
            g.text(0, y, label, 10.5, bold=model == "KRR")
            if gx != fx:
                g.rect(min(gx, fx), y-.5, abs(gx-fx), 1.05, "soft")
            g.dot(gx, y, 3.1, "blue")
            g.dot(fx, y, 2.85, "rust", square=True)
            g.text(425, y, f"{gene:.3f}", 10.2, "blue", "r", model == "KRR")
            g.text(479, y, f"{family:.3f}", 10.2, "rust", "r", model == "KRR")

    g.panel(0, 9, "A", "Matched training sets (336--475 genes per fold)")
    split_legend(g, 9, 305)
    headers(23)
    g.text(258, 23, f"Random ranking = {chance:.3f}", 10.1, "muted", "c")
    models = [("Family ridge", "family_ridge"), ("Symbol prefix", "prefix3"),
              ("Joint linear softmax", "combined_linear"), ("ESM-2 MLP", "esm2_mlp"),
              ("GenePT MLP", "genept_mlp"), ("Joint MLP", "combined_mlp"),
              ("Fixed two-input KRR", "fixed_2"), ("Fixed three-input KRR", "fixed_3")]
    ap_rows(bridge, models, 36)
    g.panel(0, 169, "B", "All training genes in each split (449--542 per fold)")
    headers(183)
    ap_rows(ranks, [("Symbol prefix", "prefix3"), ("Tuned three-input KRR", "KRR")], 197)
    g.rect(0, 236, 480, .6, "line")
    g.text(0, 246, "Tuned KRR hits in the top 20", 10.5, "ink", "l", True)
    ranks = ranks[ranks.model.eq("KRR")]
    gene = ranks[ranks.protocol.eq(REPEATS[0])]
    family = ranks[ranks.protocol.eq(REPEATS[1])]
    for x, cluster, count in zip((274, 409), (6, 7), reference["hits"]):
        scores = gene[f"top20_{cluster}"]
        family_score = family[f"top20_{cluster}"].item()
        g.text(x, 246, f"Cluster {cluster} ({count} hits)", 10.4, "ink", "c", True)
        g.text(x, 259, f"{scores.min():.0f}--{scores.max():.0f}", 10.5, "blue", "c", True)
        g.text(x, 272, f"{family_score:.0f}", 10.5, "rust", "c", True)
    for y, label, color in [(259, "Gene holdout", "blue"), (272, "Family holdout", "rust")]:
        g.dot(4, y, 3, color, color == "rust")
        g.text(15, y, label, 10.4, color)
    return g.finish()


def rescue_ap():
    """Score every model on the same 141 genes in both holdout schemes."""
    scores = pd.read_csv(RESULTS / "transfer_scores.csv.gz").query("pooling == 'raw'")
    preds = pd.read_csv(F / "gcp_nextgen/stage4/artifacts/development_oof.csv.gz")
    single = preds.loc[preds.model.eq("mkl_only_esmc6b") & preds.benchmark.isin(scores.panel),
                       ["benchmark", "gene", "fold", "pred6"]]
    scores = scores.merge(single.rename(columns={"benchmark": "panel", "pred6": "esmc6b"}),
                          on=["panel", "gene", "fold"], how="left", validate="one_to_one")
    genes = scores.query("panel == 'a_rescue'").set_index("gene", verify_integrity=True)
    families = scores.query("panel == 'b_rescue'").set_index("gene", verify_integrity=True)
    matched = genes.loc[families.index]
    if (len(genes), len(families), families.family.nunique(), families.hit.sum()) != (163, 141, 25, 16):
        raise ValueError("Unexpected rescue cohort")
    if not matched.hit.equals(families.hit):
        raise ValueError("Inconsistent rescue labels across holdouts")
    models = ["primary_family", "primary_KRR", "esmc6b", "primary_MKL", "rescue_nested"]
    return pd.DataFrame({
        panel: {key: average_precision_score(data.hit, data[key]) for key in models}
        for panel, data in [("a_on_b", matched), ("b_rescue", families)]
    })


def transfer():
    table = rescue_ap()
    keys = [("Batch~0 family ridge", "primary_family"), ("Batch~0 KRR (3 inputs)", "primary_KRR"),
            ("Batch~0 KRR (ESM-C 6B)", "esmc6b"), ("Batch~0 MKL", "primary_MKL"),
            ("Batch~1 KRR (3 inputs)", "rescue_nested")]
    g = Drawing("transfer", 141)
    g.text(0, 10, "Cluster 6 enrichment in batch~1", 11.1, bold=True)
    split_legend(g, 10, 295)
    ap_comparison(g, [(label, table.loc[key]) for label, key in keys], ["a_on_b", "b_rescue"],
                  .8, [0, .2, .4, .6, .8], "Average precision")
    return g.finish()


def fine():
    z = pd.read_csv(F / "validation/inputs/approved_markers.csv.gz")
    q = z.loc[z.louvain == 6].pivot(index=["gene", "batch"], columns="difflouvain", values="cells").fillna(0)
    g = Drawing("fine", 151)
    colors = ["ink", "teal", "ochre", "soft", "pale"]
    groups = ["15", "7-1", "10", "1"]
    g.panel(84, 10, "A", "Batch~0")
    g.panel(307, 10, "B", "Batch~1")
    g.text(0, 31, "TF", 10.7, "muted", bold=True)
    width = 170
    for origin in (84, 307):
        g.text(origin-7, 31, r"$n$", 10.5, "muted", "r")
        for tick in (0, 50, 100):
            x = origin+width*tick/100
            g.rect(x, 34, .5, 88, "line")
            label = r"100\%" if tick == 100 else str(tick)
            g.text(x, 30, label, 9.6, "muted", "c")
    for i, symbol in enumerate(["FERD3L", "MSGN1", "CDX1", "CDX2"]):
        y = 47+22*i
        g.text(0, y, rf"\emph{{{symbol}}}", 10.8)
        for batch, origin in enumerate((84, 307)):
            values = q.loc[(symbol, batch), :]
            total = int(values.sum())
            g.text(origin-7, y, str(total), 10.5, "muted", "r")
            counts = [values[name] for name in groups]
            x = origin
            for j, count in enumerate([*counts, total-sum(counts)]):
                bar = count/total*width
                if bar:
                    g.rect(x, y-7, bar, 14, colors[j])
                    if x > origin and bar > .8:
                        g.rect(x, y-7, .55, 14, "white")
                if count/total >= .155:
                    g.text(x+bar/2, y, rf"{100*count/total:.0f}\%", 10.3,
                           "white" if j < 2 else "ink", "c")
                x += bar
    g.text(0, 139, "Subcluster", 10.6, "muted")
    for x, color, label in zip([84, 148, 215, 280, 354], colors, [*groups, f"Other {len(q.columns)-len(groups)} subclusters"]):
        g.rect(x, 134.5, 9, 8, color)
        g.text(x+13, 139, label, 10.1)
    return g.finish()


def relatives():
    df = pd.read_csv(RESULTS / "exchange_sensitivity.csv")
    g = Drawing("relatives", 135)
    for x, color, label, square in [(149, "ink", "Related TFs in training", False),
                                    (289, "muted", "Matched replacements", True)]:
        g.dot(x, 10, 3.6, color, square)
        if square:
            g.rect(x-2.2, 7.8, 4.4, 4.4, "white")
        g.text(x+9, 10, label, 10.1)
    for tick in (0, .25, .5, .75, 1):
        x = 153 + 296*tick
        g.rect(x, 23, .8 if tick == .5 else .45, 80, "muted" if tick == .5 else "line")
        g.text(x, 112, rf"{tick*100:g}\%", 10.1, "muted", "c")
    g.rect(0, 61, 480, .55, "line")
    g.text(301, 127, "Pairs with hit ranked higher", 10.1, "muted", "c")
    for i, (cluster, method) in enumerate([(6, "kernel"), (6, "prefix"), (7, "kernel"), (7, "prefix")]):
        v = df[(df.cluster == cluster) & (df.model == method) & (df.assignment == "minimum")].iloc[0]
        y = 32+18*i+6*(i>=2)
        g.text(0, y, f"Cluster {cluster}, " + ("KRR" if method == "kernel" else "prefix"), 10.6)
        left = 153 + 296*v.family_omit
        right = 153 + 296*v.family_retain
        g.rect(min(left,right), y-.7, abs(right-left), 1.4, "soft")
        g.dot(left, y, 3.5, "muted", True)
        g.rect(left-2.1, y-2.1, 4.2, 4.2, "white")
        g.dot(right, y, 3.7, "ink")
        g.text(left-7, y, rf"{100*v.family_omit:.1f}\%", 10.1, "muted", "r")
        g.text(right+7, y, rf"{100*v.family_retain:.1f}\%", 10.1, "ink")
    return g.finish()


def all_figures():
    for fn in (overview, expression, errors, matched, relatives, transfer, fine):
        yield fn()


def rows(table):
    return "\n".join(" & ".join(str(cell) for cell in row) + r"\\" for row in table)


def tables():
    original = pd.read_csv(ORIGINAL / "model_metrics.csv").set_index("model")
    detail = pd.read_csv(ORIGINAL / "per_cluster_metrics.csv").set_index(["model", "cluster"])
    rescue = pd.read_csv(ORIGINAL / "batch1_enrichment_ranking_metrics.csv").set_index(["model", "cluster"], verify_integrity=True)
    a, b = [], []
    for m, label in METHODS.items():
        z = original.loc[m]
        rho = "---" if pd.isna(z.differentiated_spearman) else f"{z.differentiated_spearman:.3f}"
        corr = [rescue.loc[(m,c),"spearman_log2odds_enrichment"] for c in [6,7,8]]
        rank = ["---" if pd.isna(v) else f"${v:.3f}$" for v in corr]
        ap = rescue.loc[(m,6),"average_precision"]
        a.append([label, f"{100*z.mae:.2f}", f"{100*z.differentiated_mae:.2f}", f"{z.kl:.4f}", rho,
                  *rank, f"{ap:.3f}"])
    for c in range(9):
        row = [c]
        for m in ["training_mean","family_linear","combined_mlp"]:
            z=detail.loc[m,c]
            row.extend([f"{100*z.mae:.2f}", r"$\approx 0$" if abs(z.r2) < .0005 else f"\u0024{z.r2:.3f}\u0024"])
        b.append(row)
    yield "original", rows(a)
    yield "clusters", rows(b)
    dist = pd.read_csv(RESULTS / "distribution_metrics.csv")
    d = dist[dist.repeat == "mean"].set_index(["screen","model","protocol"])
    for screen in ["pooled","primary"]:
        tab=[]
        for m,label in {**METHODS, "family_shrink10":"Shrunken family mean"}.items():
            line = [label]
            for protocol in REPEATS:
                z = d.loc[screen,m,protocol]
                line.extend([f"{z.mae_pp:.3f}",f"{z.diff_mae_pp:.3f}", f"{z.kl:.4f}"])
            tab.append(line)
        yield "dist_" + screen, rows(tab)
    comp = pd.read_csv(RESULTS / "primary_ranking.csv")
    comp = comp.groupby(["model","pooling","protocol"]).macro_ap.mean()
    variants = [("raw","Raw"),("margin","Centered"),("train_z","Scaled"),("midrank","Midranks")]
    table = []
    for key,label in [("mean","Training mean"),("family_ridge","Family ridge"),("prefix3","Prefix"),
                      ("KRR","Tuned three-input KRR")]:
        table.append([label]+[f"{comp.loc[key,m,s]:.3f}" for s in REPEATS for m,_ in variants])
    yield "scores",rows(table)
    cloud = pd.read_csv(RESULTS / "validation_distance_means.csv").set_index("model")
    arms = [("Shared reference","shared_template"),("Family ridge","family_ridge"),
            ("Three-input KRR","three_input_krr"),("CellFlow","cellflow"),("Adapted State","state")]
    yield "distances", rows([
        [label] + [
            f"{value:.2f}" if metric == "exact_W2_squared" else f"{value:.3g}"
            for metric, value in cloud.loc[key].items()
        ]
        for label, key in arms
    ])
