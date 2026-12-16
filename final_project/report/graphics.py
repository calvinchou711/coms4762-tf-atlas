"""Editable native LaTeX figures and result tables generated from local evidence."""
from pathlib import Path

import numpy as np
import pandas as pd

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

    def finish(self):
        return (self.name, rf"\expandafter\newcommand\csname figure@{self.name}\endcsname{{%" + "\n" +
                rf"\begingroup\setlength{{\unitlength}}{{1bp}}\begin{{picture}}(480,{self.h})%" +
                "\n" + "%\n".join(self.lines) + "%\n" + r"\end{picture}\endgroup}")


def overview():
    g = Drawing("overview", 127)
    for x, name, c in [(0, "1   Represent each TF", "blue"), (168, "2   Predict nine fractions", "green"),
                       (335, "3   Vary family coverage", "rust")]:
        g.rect(x, 1, 145, 1.8, c)
        g.text(x, 15, name, 11.9, c, bold=True)
    for x in [155, 322]:
        g.text(x, 58, r"$\longrightarrow$", 13, "muted", "c")
    for y, name, row in [(38, "Protein", [2,5,3,6,1,4,3,6,2,5,4,2]),
                         (65, "Gene text", [3,1,3,4,6,5,1,2,3,4,3,6])]:
        g.text(0, y, name)
        for i, strength in enumerate(row):
            g.rect(56+7*i, y-6, 6, 12, f"blue!{strength*16}!white")
    g.text(0, 90, "Protein and text embeddings")
    g.text(0, 105, "Baselines include family")
    g.text(0, 118, "labels and the training mean.")
    # The bars show one measured response. Only the embeddings and splits
    # are schematic. Include empty clusters when computing the nine fractions.
    cells = pd.read_csv(F / "validation/inputs/approved_markers.csv.gz")
    example = cells.loc[(cells.batch == 0) & (cells.gene == "FERD3L")]
    counts = example.groupby("louvain").cells.sum().reindex(range(9), fill_value=0)
    fractions = counts / counts.sum()
    if not (0 < fractions.max() <= .40):
        raise ValueError("Check the scale of the example response")
    for pct in (0, 20, 40):
        y = 78 - pct * 1.16
        g.text(190, y, rf"{pct}\%", 9.6, "muted", "r")
        g.rect(193, y, 119, .6, "line" if pct else "muted")
    for i, fraction in enumerate(fractions):
        h = 116 * fraction
        x = 195+13.25*i
        if h:
            g.rect(x, 78-h, 9, h, "green" if i >= 6 else "soft")
        g.text(x+4.5, 87, str(i), 10, "muted", "c")
    g.text(252, 98, "Cluster", 9.6, "muted", "c")
    g.text(193, 27, r"Cells (\%)", 9.6, "muted")
    g.text(168, 106, r"\emph{FERD3L}, day 7")
    g.text(168, 118, f"{counts[6]} of {counts.sum()} cells in cluster 6", color="green")
    for y, name, test in [(39, "Gene", set([1])), (68, "Family", {0,1,2})]:
        g.text(335, y, name)
        for j, family in enumerate("AAABBB"):
            x = 376+17*j
            g.rect(x, y-8, 15, 16, "rust" if j in test else "pale")
            g.text(x+7.5, y, family, 10.3, "white" if j in test else "ink", "c", True)
    g.text(335, 92, "A and B denote families.")
    g.text(335, 105, "Gray genes in training")
    g.text(335, 118, "Orange genes held out", color="rust")
    return g.finish()


def expression():
    df = pd.read_csv(RESULTS / "marker_cpm.csv")
    genes = ["FBN2", "TAGLN", "KRT8", "KRT18", "ZIC1", "SLC1A3"]
    g = Drawing("markers", 110)
    g.text(1, 10, "Cluster", 11.2, "muted", bold=True)
    g.text(113, 10, "Cells", 11.2, "muted", "r", True)
    for i, symbol in enumerate(genes):
        x = 125 + 59.2*i
        g.text(x+28.5, 10, r"\emph{" + symbol + "}", 10.9, "muted", "c")
        for j, v in enumerate(df[symbol]):
            m = v == df[symbol].max()
            g.rect(x, 21 + 22*j, 57, 20, "green" if m else "pale")
            g.text(x+28.5, 31+22*j, f"{v:.3g}", 10.9, "white" if m else "ink", "c", m)
    for j, z in df.iterrows():
        g.text(1, 31+22*j, str(z.cluster).replace("-", "--"), 11)
        g.text(113, 31+22*j, f"{z.cells:,}", 10.9, "ink", "r")
    return g.finish()


def errors():
    g = Drawing("errors", 160)
    raw = pd.read_csv(RESULTS / "distribution_paired.csv")
    df = raw[(raw.model == "combined_mlp") & (raw.reference == "training_mean")]
    for x, title in [(3, "Target and split"), (230, "All nine clusters"), (399, "Clusters 6 to 8")]:
        g.text(x, 10, title, 11.3, "ink", "l" if x == 3 else "c", True)
    g.rect(0, 21, 480, .6, "line")
    g.rect(0, 75, 480, .6, "line")
    for x, metric in [(230, "mae_pp"), (399, "diff_mae_pp")]:
        for tick in [-.08,-.04,0,.04,.08]:
            xp = x + tick*875
            g.rect(xp, 23, .8 if tick == 0 else .45, 103, "muted" if tick == 0 else "line")
            g.text(xp, 139, "0" if tick == 0 else f"\u0024{tick:+.2f}\u0024", 10.1, "muted", "c")
        for row, (screen, scheme) in enumerate((s,t) for s in ["pooled","primary"] for t in REPEATS):
            v = df[(df.metric == metric) & (df.screen == screen) & (df.protocol == scheme)].iloc[0]
            label = ["Both screens", "Primary only"][row//2]
            unit = ["genes", "families"][row%2]
            y = 35+25*row+(5 if row>=2 else 0)
            c = ["blue","rust"][row%2]
            if metric == "mae_pp":
                g.text(3, y, f"{label}, {unit}", 10.8, c, bold=(row%2==1))
            g.rect(x + v.lower*875, y-.9, (v.upper-v.lower)*875, 1.8, c)
            for end in (v.lower,v.upper):
                g.rect(x + end*875-.55, y-3, 1.1, 6, c)
            g.dot(x+v.delta*875, y, 3.6, c, row%2)
    g.text(315, 153, "Change in MAE (percentage points)", 10.1, "muted", "c")
    return g.finish()


def comparison(name, rows, xlim, panels, headings, rowheight=19):
    h = 37 + rowheight*len(rows)
    g = Drawing(name, h)
    g.text(0, 9, headings[0], 11.5, "ink", bold=True)
    for i, (label, _) in enumerate(rows):
        g.text(0, 38+i*rowheight, label, 10.9)
    g.rect(0, 22, 480, .6, "line")
    for col, (kind, x, color) in enumerate([(panels[0],146,"blue"),(panels[1],321,"rust")]):
        g.text(x+65, 9, headings[1+col], 11.5, color, "c", True)
        for tick in np.linspace(0, xlim, 5):
            start = x+124*tick/xlim
            g.rect(start, 23, .5, h-42, "line")
            g.text(start, h-7, f"{tick:.1f}", 9.9, "muted", "c")
        for i, (_, values) in enumerate(rows):
            v=values[kind]
            y=38+i*rowheight
            if not 0 <= v <= xlim:
                raise ValueError("A bar would exceed the scale")
            g.rect(x, y-4, 124*v/xlim, 8, color)
            g.text(x+158, y, f"{v:.3f}", 10.6, color, "r")
    return g.finish()


def matched():
    df = pd.read_csv(RESULTS / "bridge.csv")
    table = df[df.pooling.eq("raw")].groupby(["model","protocol"]).macro_ap.mean().unstack()
    models = [("Family ridge","family_ridge"), ("Symbol prefix","prefix3"), ("Joint linear softmax","combined_linear"),
              ("ESM-2 MLP","esm2_mlp"), ("GenePT MLP","genept_mlp"), ("Joint MLP","combined_mlp"), ("Two-input KRR","fixed_2"), ("Three-input KRR","fixed_3")]
    return comparison("matched", [(label,table.loc[key]) for label,key in models], .4, REPEATS,
                      ["Mean AP","Genes held out","Families held out"], rowheight=17)


def transfer():
    df = pd.read_csv(RESULTS / "transfer_summary.csv")
    table = df[(df.pooling == "raw") & (df.unit == "family")].pivot(index="model",columns="panel",values="AP")
    keys = [("Primary family ridge","primary_family"),("Primary KRR","primary_KRR"),
            ("Primary MKL","primary_MKL"),("Rescue only","rescue_nested")]
    return comparison("transfer", [(label,table.loc[key]) for label,key in keys], .8, ["a_on_b","b_rescue"],
                      ["Rescue AP","Genes held out","Families held out"])


def fine():
    z = pd.read_csv(F / "validation/inputs/approved_markers.csv.gz")
    q = z.loc[z.louvain == 6].pivot(index=["gene", "batch"], columns="difflouvain", values="cells").fillna(0)
    g = Drawing("fine", 129)
    colors = ["blue", "rust", "green", "pale"]
    names = ["15", "7-1", "10"]
    g.text(0, 9, "Fine group", 10.7, "muted", bold=True)
    for x, color, label in zip([93, 176, 257, 337], colors, [*names, "All other groups"]):
        g.rect(x, 4, 11, 10, color)
        g.text(x+15, 9, label, 10.6)
    g.rect(0, 21, 480, .6, "line")
    g.text(0, 32, "TF", 11, "muted", bold=True)
    for x, label in [(89, "Primary screen"), (308, "Rescue screen")]:
        g.text(x-8, 32, "Cells", 10, "muted", "r")
        g.text(x+85, 32, label, 11, "ink", "c", True)
    for i, symbol in enumerate(["FERD3L", "MSGN1", "CDX1", "CDX2"]):
        y = 52 + i*22
        g.text(0, y, rf"\emph{{{symbol}}}", 10.9)
        for batch, x in enumerate((89, 308)):
            v = q.loc[(symbol, batch), :]
            n = int(v.sum())
            g.text(x-8, y, str(n), 10.6, "muted", "r")
            w = [v[k] for k in names]
            for j, count in enumerate([*w, n-sum(w)]):
                width = count/n*171
                if width:
                    g.rect(x, y-8.5, width, 17, colors[j])
                if width >= 29:
                    g.text(x+width/2, y, rf"{100*count/n:.0f}\%", 10.3,
                           "white" if j < 3 else "muted", "c", j < 3)
                x += width
    return g.finish()


def relatives():
    df = pd.read_csv(RESULTS / "exchange_sensitivity.csv")
    g = Drawing("relatives", 142)
    for x,c,s,sq in [(126,"blue","Relatives in training",False),(281,"rust","Matched replacements",True)]:
        g.dot(x, 9, 3.8, c, sq)
        g.text(x + 10, 9, s, 10.9, c, bold=True)
    for tick in [0,.25,.5,.75,1]:
        xp = 141+318*tick
        g.rect(xp, 23, .8, 89, "muted" if tick == .5 else "line")
        g.text(xp, 122, f"{tick*100:g}" + r"\%", 10.4, "muted", "c")
    g.text(300, 136, "Pairs with hit ranked higher", 10.4, "muted", "c")
    g.rect(0, 67, 480, .6, "line")
    for i,(cluster,model) in enumerate([(6,"kernel"), (6,"prefix"), (7,"kernel"), (7,"prefix")]):
        v=df[(df.cluster==cluster)&(df.model==model)&(df.assignment=="minimum")].iloc[0]
        y=33+i*21+(5 if i>=2 else 0)
        g.text(0, y, f"Cluster {cluster}, " + ("KRR" if model=="kernel" else "prefix"),10.7)
        left=141+318*v.family_omit
        right=141+318*v.family_retain
        g.rect(left,y-.85,right-left,1.7,"soft")
        g.dot(left,y,3.6,"rust",True)
        g.dot(right,y,4,"blue")
        g.text(left-7,y,rf"{100*v.family_omit:.1f}\%",10.2,"rust","r")
        g.text(right+7,y,rf"{100*v.family_retain:.1f}\%",10.2,"blue")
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
                      ("KRR","Three-input KRR")]:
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
