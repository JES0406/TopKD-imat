"""Figures and geometry tables for the scratch grid (results/scratch_grid), W5.

    uv run --with matplotlib --with scikit-learn --with umap-learn \
        python scripts/analyse_scratch_grid.py --clouds <dir with the tmp/clouds-s0 tarball extracted>

Reads only result files: ``results/scratch_grid`` (runs.csv, runs/*/metrics.csv, the
analysis CSVs) and the seed-0 test-set clouds (``<config>_s0/CIFAR-10*/clouds_test.npz`` and
``Baseline_sup_s0/teacher/clouds_test.npz``), which are not in git. Writes
``results/scratch_grid/figures/*.png`` and ``results/scratch_grid/analysis/geometry_pair2_s0.csv``.

Every geometry number is on the last Layer Pair (pair_2, the classifier's input), in the
same consecutive test batches of 64 as ``test_topology.json``. ``--no-umap`` skips UMAP.
"""

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree  # noqa: E402
from scipy.spatial.distance import pdist, squareform  # noqa: E402
from scipy.stats import kurtosis, skew, spearmanr  # noqa: E402

GRID = Path("results/scratch_grid")
BATCH = 64
CLASSES = ["avión", "coche", "pájaro", "gato", "ciervo", "perro", "rana", "caballo", "barco", "camión"]

# One colour per loss family (validated categorical slots 1-3 + neutral), marker per Condition,
# fill per supervision (filled = con etiquetas, hollow = sin etiquetas).
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
FAMILY = {"Baseline": "#8c8c8c", "KD": "#257de0", "pi": "#f47230", "matched": "#00b894"}
MARKER = {"Baseline": "D", "KD": "s", "Top": "^", "KD+Top": "o"}

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.grid": True,
        "grid.color": GRIDC,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
        "lines.linewidth": 1.6,
    }
)


def family(cfg: str) -> str:
    if cfg.startswith("Baseline"):
        return "Baseline"
    if "matched" in cfg:
        return "matched"
    if "-pi" in cfg:
        return "pi"
    return "KD"


def condition(cfg: str) -> str:
    return {"Baseline": "Baseline", "KD": "KD", "Top": "Top", "KDTop": "KD+Top"}[
        cfg.split("_")[0].split("-")[0]
    ]


def label(cfg: str) -> str:
    loss = {"pi": " · h0-pi-norm", "matched": " · h0-matched"}.get(family(cfg), "")
    pairs = " · 3 pares" if "allpairs" in cfg else ""
    sup = "con etiquetas" if cfg.endswith("_sup") else "sin etiquetas"
    return f"{condition(cfg)}{loss}{pairs} · {sup}"


def style(cfg: str) -> dict:
    c = FAMILY[family(cfg)]
    return dict(
        color=c,
        marker=MARKER[condition(cfg)],
        markerfacecolor=c if cfg.endswith("_sup") else "white",
        markeredgecolor=c,
    )


# --------------------------------------------------------------------------- geometry


def load_clouds(root: str) -> dict:
    clouds = {"Teacher": np.load(f"{root}/Baseline_sup_s0/teacher/clouds_test.npz")}
    for f in sorted(glob.glob(f"{root}/*_s0/CIFAR-10*/clouds_test.npz")):
        clouds[os.path.basename(os.path.dirname(os.path.dirname(f)))[:-3]] = np.load(f)
    labels = clouds["Teacher"]["labels"]
    for k, v in clouds.items():
        if not (v["labels"] == labels).all():
            raise ValueError(f"{k}: labels differ from the Teacher's (not the same test order)")
    return clouds


def batch_mst(x: np.ndarray):
    """Normalised distances, MST edges (i, j) and their lengths for one batch."""
    d = squareform(pdist(x.astype(np.float64)))
    d /= d[~np.eye(len(x), dtype=bool)].mean()
    t = minimum_spanning_tree(d + 1e-12 * (1 - np.eye(len(x)))).tocoo()
    return t.row, t.col, t.data


def batches(n: int):
    return [slice(s, s + BATCH) for s in range(0, n - BATCH + 1, BATCH)]


def mst_cut_stats(X, y) -> dict:
    """Cut the 9 longest MST edges of each batch: what do the 10 pieces look like?"""
    out = []
    for b in batches(len(X)):
        i, j, w = batch_mst(X[b])
        yy = y[b]
        order = np.argsort(w)[::-1]
        keep = np.ones(len(w), bool)
        keep[order[:9]] = False
        g = sp.coo_matrix((w[keep], (i[keep], j[keep])), shape=(BATCH, BATCH))
        n, comp = connected_components(g, directed=False)
        sizes = np.bincount(comp)
        out.append(
            dict(
                cut_singletons=(sizes == 1).sum(),
                cut_largest=sizes.max(),
                cut_pieces_ge3=(sizes >= 3).sum(),
                cut_purity=sum(np.bincount(yy[comp == c]).max() for c in range(n)) / BATCH,
                median_death=np.median(w),
                gap=w[order[:9]].mean() / w[order[9:]].mean(),
            )
        )
    return pd.DataFrame(out).mean().to_dict()


def global_stats(X, y) -> dict:
    X = X.astype(np.float64)
    Xc = X - X.mean(0)
    mus = np.stack([Xc[y == c].mean(0) for c in range(10)])
    total = (Xc**2).sum() / len(Xc)
    between = sum((y == c).mean() * (mus[c] ** 2).sum() for c in range(10))
    ev = np.clip(np.linalg.eigvalsh(np.cov(Xc.T))[::-1], 0, None)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    p1 = Xc @ vt[0]
    p1 = p1 if skew(p1) >= 0 else -p1
    eta2 = sum((y == c).sum() * (p1[y == c].mean() - p1.mean()) ** 2 for c in range(10)) / (
        (p1 - p1.mean()) ** 2
    ).sum()

    def ridge_acc(Z):  # linear separability, 2-fold on the test cloud
        Z1 = np.hstack([Z, np.ones((len(Z), 1))])
        Y = np.eye(10)[y]
        even = np.arange(len(Z)) % 2 == 0
        accs = []
        for tr, te in [(even, ~even), (~even, even)]:
            W = np.linalg.solve(Z1[tr].T @ Z1[tr] + 1e-3 * np.eye(Z1.shape[1]), Z1[tr].T @ Y[tr])
            accs.append(((Z1[te] @ W).argmax(1) == y[te]).mean())
        return float(np.mean(accs))

    ncc = (((Xc[:, None, :] - mus[None]) ** 2).sum(-1).argmin(1) == y).mean()
    std = X.std(0)
    return dict(
        eff_rank=ev.sum() ** 2 / (ev**2).sum(),
        pc1_var_share=ev[0] / ev.sum(),
        pc1_class_eta2=eta2,
        pc1_skew=skew(p1),
        pc1_kurtosis=kurtosis(p1),
        pc1_norm_spearman=abs(spearmanr(p1, np.linalg.norm(X, axis=1))[0]),
        dead_channels=int((std < 1e-3 * std.max()).sum()),
        between_class_var_share=between / total,
        nearest_centroid_acc=ncc,
        linear_acc_2fold=ridge_acc(Xc),
    )


def gaussian_null(X, rng) -> dict:
    """The same batch statistics on a Gaussian with the cloud's mean and covariance."""
    X = X.astype(np.float64)
    g = rng.multivariate_normal(X.mean(0), np.cov(X.T), size=len(X), method="eigh")
    ws = [np.sort(batch_mst(g[b])[2]) for b in batches(len(g))]
    return dict(
        null_median_death=float(np.median(np.concatenate(ws))),
        null_gap=float(np.mean([w[-9:].mean() / w[:-9].mean() for w in ws])),
    )


def geometry_table(clouds) -> pd.DataFrame:
    y = clouds["Teacher"]["labels"]
    rng = np.random.default_rng(0)
    rows = []
    for name, v in clouds.items():
        X = v["pair_2"]
        r = {"run": name}
        r.update(global_stats(X, y))
        r.update(mst_cut_stats(X, y))
        r.update(gaussian_null(X, rng))
        rows.append(r)
        print(f"geometry: {name}", flush=True)
    return pd.DataFrame(rows).set_index("run")


# --------------------------------------------------------------------------- figures

MAIN = [
    "Baseline_sup",
    "KD_sup",
    "KD_free",
    "Top-pi_sup",
    "Top-matched_sup",
    "KDTop-pi_sup",
    "KDTop-pi_free",
    "KDTop-matched_sup",
    "KDTop-matched_free",
    "KDTop-pi-allpairs_sup",
    "KDTop-pi-allpairs_free",
    "KDTop-matched-allpairs_sup",
    "KDTop-matched-allpairs_free",
]


def fig_accuracy(runs: pd.DataFrame, probe_ref: pd.DataFrame, out: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.7, 1.2]})
    for k, cfg in enumerate(MAIN[::-1]):
        acc = runs[runs.config == cfg].test_acc.values * 100
        st = style(cfg)
        a.errorbar(acc.mean(), k, xerr=acc.std(ddof=1), fmt="none", ecolor=st["color"], lw=1.2)
        a.plot(acc, [k] * 3, "|", color=st["color"], ms=7, alpha=0.6)
        a.plot(acc.mean(), k, ms=7, ls="none", **st)
    base = runs[runs.config == "Baseline_sup"].test_acc.mean() * 100
    kd = runs[runs.config == "KD_sup"].test_acc.mean() * 100
    for x, t in [(base, "media Baseline"), (kd, "media KD")]:
        a.axvline(x, color=INK2, lw=0.8, ls=":")
        a.text(x - 0.03, -1.0, t, color=INK2, ha="right", va="center", fontsize=7.5)
    a.set_yticks(range(len(MAIN)), [label(c) for c in MAIN[::-1]])
    a.set_ylim(-1.5, len(MAIN) - 0.5)
    a.axhspan(-0.5, 3.5, color="#f4f4f4", zorder=-1, lw=0)
    a.text(82.5, 3.3, "ablación: término Top en los 3 pares de capas", fontsize=7.5,
           color=INK2, va="top")
    a.set_xlabel("precisión en test (%) · media ± desv. típica, 3 semillas (rayas: cada semilla)")
    a.set_title("(a) Students con cabeza entrenada")
    a.set_xlim(82.4, 87.0)
    a.grid(axis="y", visible=False)

    def probe(model):
        return probe_ref[probe_ref.model == model].probe_accuracy.values * 100

    untrained = np.concatenate(
        [probe(f"student_scratch_untrained_s{s}")[:1] for s in range(3)]
    )  # bn as-built
    vals = [
        ("sin\nentrenar", untrained, FAMILY["Baseline"], "white"),
        ("Top\npi-norm", runs[runs.config == "Top-pi_free"].probe_acc.values * 100,
         FAMILY["pi"], "white"),
        ("Top\nmatched", runs[runs.config == "Top-matched_free"].probe_acc.values * 100,
         FAMILY["matched"], "white"),
        ("KD", runs[runs.config == "KD_free"].probe_acc.values * 100, FAMILY["KD"], "white"),
        ("Teacher", probe("teacher"), INK, INK),
    ]
    for k, (name, v, c, face) in enumerate(vals):
        b.bar(k, v.mean(), width=0.62, color=c if face != "white" else "white", edgecolor=c,
              lw=1.6, hatch=None)
        b.text(k, v.mean() + 1.5, f"{v.mean():.1f}", ha="center", fontsize=8, color=INK)
    b.set_xticks(range(len(vals)), [v[0] for v in vals], fontsize=8)
    b.set_ylim(0, 100)
    b.set_ylabel("precisión de la cabeza de sondeo en test (%)")
    b.set_title("(b) Sin etiquetas: cabeza de sondeo lineal")
    b.grid(axis="x", visible=False)
    handles = [
        Line2D([], [], ls="none", ms=7, **style(c))
        for c in ["Baseline_sup", "KD_sup", "KDTop-pi_sup", "KDTop-matched_sup", "KDTop-pi_free"]
    ]
    a.legend(handles, ["Baseline", "KD", "h0-pi-norm", "h0-matched", "hueco = sin etiquetas"],
             loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=7.5, ncols=5)
    fig.tight_layout()
    fig.savefig(out / "fig1_precision.png")
    plt.close(fig)


def fig_curves(metrics: pd.DataFrame, out: Path):
    m = metrics.groupby(["config", "epoch"]).mean(numeric_only=True).reset_index()
    show = ["Baseline_sup", "KD_sup", "KDTop-pi_sup", "KDTop-matched_sup", "Top-pi_sup",
            "Top-matched_sup"]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    a, b, c, d = ax.ravel()
    for cfg in show:
        r = m[m.config == cfg]
        ls = "--" if cfg.startswith("Top-") else "-"
        a.plot(r.epoch, r.val_acc * 100, ls=ls, color=FAMILY[family(cfg)], label=label(cfg))
    a.set_ylim(80, 88)
    a.set_xlim(36, 60)
    for e in (37, 45, 52):
        a.axvline(e + 0.5, color=INK2, lw=0.6, ls=":")
        a.text(e + 0.7, 87.6, "lr ÷10", fontsize=7, color=INK2)
    a.set_xlabel("época")
    a.set_ylabel("precisión en validación (%)")
    a.set_title("(a) Validación, épocas 36–60 (media de 3 semillas)")
    a.legend(fontsize=7, loc="lower right")

    for cfg in ["Baseline_sup", "KD_sup"]:
        r = m[m.config == cfg]
        col = FAMILY[family(cfg)]
        b.plot(r.epoch, r.train_acc * 100, color=col, lw=1.0, ls="--")
        b.plot(r.epoch, r.val_acc * 100, color=col, label=label(cfg))
    b.plot([], [], color=INK2, ls="--", lw=1.0, label="entrenamiento (con aumentado)")
    b.plot([], [], color=INK2, label="validación")
    b.axhline(94.37, color=INK, lw=0.8, ls=":")
    b.text(2, 94.6, "Teacher en test: 94.4 %", fontsize=7.5, color=INK)
    b.set_ylim(40, 97)
    b.set_xlabel("época")
    b.set_ylabel("precisión (%)")
    b.set_title("(b) Entrenamiento ≈ validación: el Student no sobreajusta")
    b.legend(fontsize=7, loc="lower right")

    for cfg, col in [("KDTop-pi_sup", FAMILY["pi"]), ("KDTop-matched_sup", FAMILY["matched"])]:
        r = m[m.config == cfg]
        if cfg == "KDTop-pi_sup":
            c.plot(r.epoch, 2 * r.train_kd, color=FAMILY["KD"], label="w_kd · KD (= 2 · KL · T²)")
            c.plot(r.epoch, r.train_ce, color=INK2, label="CE")
        c.plot(r.epoch, r.train_top, color=col, label=f"w_top · Top ({label(cfg).split(' · ')[1]})")
    c.set_yscale("log")
    c.set_xlabel("época")
    c.set_ylabel("valor del término (escala log)")
    c.set_title("(c) Términos de la pérdida (KD+Top, con etiquetas)")
    c.legend(fontsize=7)

    for cfg, ls in [("Baseline_sup", "-"), ("KD_sup", "-"), ("KDTop-pi_sup", "-"),
                    ("Top-pi_sup", "--"), ("Top-pi_free", ":")]:
        r = m[m.config == cfg]
        d.plot(r.epoch, r.val_top_2, ls=ls, color=FAMILY[family(cfg)], label=label(cfg))
    d.set_xlabel("época")
    d.set_ylabel("h0-pi-norm frente al Teacher (último par)")
    d.set_title("(d) Distancia del perfil H0 al del Teacher (validación)")
    d.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2)
    fig.tight_layout()
    fig.savefig(out / "fig2_entrenamiento.png")
    plt.close(fig)


ORDER = [
    "Baseline_sup", "KD_sup", "KD_free",
    "Top-pi_sup", "Top-pi_free", "Top-matched_sup",
    "Top-matched_free", "KDTop-pi_sup", "KDTop-pi_free",
    "KDTop-matched_sup", "KDTop-matched_free", "KDTop-pi-allpairs_sup",
    "KDTop-pi-allpairs_free", "KDTop-matched-allpairs_sup", "KDTop-matched-allpairs_free",
]


def trained_terms(cfg: str) -> tuple[bool, bool, bool]:
    """Which of CE, KD, Top the configuration trains on."""
    return cfg.endswith("_sup"), condition(cfg) in ("KD", "KD+Top"), condition(cfg) in (
        "Top", "KD+Top")


def fig_per_model(metrics: pd.DataFrame, out: Path):
    """One panel per configuration: accuracy curves, and the loss terms it trains on."""
    g = metrics.groupby(["config", "epoch"])
    mean, lo, hi = g.mean(numeric_only=True), g.min(numeric_only=True), g.max(numeric_only=True)
    w = metrics.groupby("config")[["w_kd", "w_top"]].first()

    def band(ax, cfg, col, color, scale=1.0, **kw):
        e = mean.loc[cfg].index
        ax.plot(e, mean.loc[cfg][col] * scale, color=color, **kw)
        ax.fill_between(e, lo.loc[cfg][col] * scale, hi.loc[cfg][col] * scale, color=color,
                        alpha=0.18, lw=0)

    # accuracy
    fig, axes = plt.subplots(5, 3, figsize=(11, 13), sharex=True, sharey=True)
    for ax, cfg in zip(axes.ravel(), ORDER, strict=True):
        col = FAMILY[family(cfg)]
        band(ax, cfg, "train_acc", col, 100, lw=1.0, ls="--")
        band(ax, cfg, "val_acc", col, 100)
        ax.axhline(94.37, color=INK, lw=0.7, ls=":")
        ax.set_title(label(cfg).replace(" · con", "\ncon").replace(" · sin", "\nsin"), fontsize=8)
        ax.set_ylim(0, 100)
        if not trained_terms(cfg)[0] and condition(cfg) == "Top":
            ax.text(30, 50, "cabeza nunca entrenada (~10 %):\nse mide con cabeza de sondeo",
                    ha="center", fontsize=7, color=INK2)
    for ax in axes[-1]:
        ax.set_xlabel("época")
    for ax in axes[:, 0]:
        ax.set_ylabel("precisión (%)")
    fig.legend([Line2D([], [], color=INK2, ls="--", lw=1), Line2D([], [], color=INK2),
                Line2D([], [], color=INK, ls=":", lw=0.7)],
               ["entrenamiento (con aumentado)", "validación", "Teacher en test (94.4 %)"],
               loc="lower center", ncols=3, fontsize=8)
    fig.suptitle("Precisión por época de cada configuración (media de 3 semillas; banda = mín–máx)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    fig.savefig(out / "fig8_precision_por_modelo.png")
    plt.close(fig)

    # loss terms, weighted as in the total loss; only the ones each model trains on
    fig, axes = plt.subplots(5, 3, figsize=(11, 13), sharex=True, sharey=True)
    for ax, cfg in zip(axes.ravel(), ORDER, strict=True):
        ce, kd, top = trained_terms(cfg)
        if ce:
            band(ax, cfg, "train_ce", INK2, label="CE")
        if kd:
            band(ax, cfg, "train_kd", FAMILY["KD"], w.loc[cfg, "w_kd"], label="w_kd · KD")
        if top:
            band(ax, cfg, "train_top", FAMILY[family(cfg)], w.loc[cfg, "w_top"],
                 label="w_top · Top")
        band(ax, cfg, "train_loss", INK, lw=0.9, ls=":", label="total")
        ax.set_yscale("log")
        ax.set_ylim(0.01, 40)
        ax.set_title(label(cfg).replace(" · con", "\ncon").replace(" · sin", "\nsin"), fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("época")
    for ax in axes[:, 0]:
        ax.set_ylabel("valor (escala log)")
    fig.legend([Line2D([], [], color=INK2), Line2D([], [], color=FAMILY["KD"]),
                Line2D([], [], color=FAMILY["pi"]), Line2D([], [], color=FAMILY["matched"]),
                Line2D([], [], color=INK, ls=":", lw=0.9)],
               ["CE (etiquetas)", "w_kd · KD", "w_top · Top (h0-pi-norm)",
                "w_top · Top (h0-matched)", "pérdida total"],
               loc="lower center", ncols=5, fontsize=8)
    fig.suptitle("Pérdida de entrenamiento por época: solo los términos con los que se entrena "
                 "cada modelo", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    fig.savefig(out / "fig9_perdida_por_modelo.png")
    plt.close(fig)


def fig_tradeoff(runs: pd.DataFrame, teacher: pd.Series, out: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3))
    for cfg in runs.config.unique():
        r = runs[runs.config == cfg]
        st = style(cfg)
        a.plot(r.h0_pi_norm, r.mst_short_same_class * 100, ls="none", ms=6, alpha=0.9, **st)
        b.plot(r.nearest_centroid_acc * 100, r.probe_acc * 100, ls="none", ms=6, alpha=0.9, **st)
    a.plot(0, teacher.mst_short_edges_same_class * 100, "*", color=INK, ms=12)
    a.annotate("Teacher", (0, teacher.mst_short_edges_same_class * 100), (0.03, 88), fontsize=8)
    a.set_xlabel("h0-pi-norm frente al Teacher  (← diagrama H0 más parecido)")
    a.set_ylabel("aristas cortas del MST que unen la misma clase (%)")
    a.set_title("(a) Copiar el diagrama no es copiar qué imágenes van juntas")
    a.set_ylim(0, 100)
    b.plot(teacher.nearest_centroid_acc * 100, 94.29, "*", color=INK, ms=12)
    b.annotate("Teacher", (teacher.nearest_centroid_acc * 100, 94.29), (85, 91), fontsize=8)
    b.set_xlabel("precisión del centroide de clase más cercano (%)  · métrica euclídea")
    b.set_ylabel("precisión de la cabeza de sondeo lineal (%)")
    b.set_title("(b) La geometría cambia; la separabilidad lineal no")
    b.set_xlim(55, 97)
    b.set_ylim(77, 96)
    b.annotate("Top · h0-pi-norm · sin etiquetas\n(16.6 %, 21.4 %), fuera del gráfico",
               (56, 78), fontsize=7, color=FAMILY["pi"])
    handles = [Line2D([], [], ls="none", ms=7, **style(c)) for c in
               ["Baseline_sup", "KD_sup", "Top-pi_sup", "KDTop-pi_sup", "KDTop-matched_sup",
                "KDTop-matched_free"]]
    a.legend(handles, ["Baseline", "KD", "Top (triángulo)", "KD+Top · h0-pi-norm",
                       "KD+Top · h0-matched", "hueco = sin etiquetas"], fontsize=7,
             loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig3_diagrama_vs_clases.png")
    plt.close(fig)


SHOW = [
    ("Teacher", "Teacher", INK),
    ("KD_sup", "KD", FAMILY["KD"]),
    ("KDTop-pi_sup", "KD+Top · h0-pi-norm", FAMILY["pi"]),
    ("KDTop-matched_sup", "KD+Top · h0-matched", FAMILY["matched"]),
    ("Top-pi_free", "Top · h0-pi-norm · sin etiquetas", FAMILY["pi"]),
    ("Top-matched_free", "Top · h0-matched · sin etiquetas", FAMILY["matched"]),
]


def fig_dimension(clouds, geo: pd.DataFrame, out: Path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    for name, lab, col in SHOW:
        X = clouds[name]["pair_2"].astype(np.float64)
        ev = np.clip(np.linalg.eigvalsh(np.cov(X.T))[::-1], 0, None)
        ls = "--" if name.endswith("_free") else "-"
        a.plot(range(1, 16), np.cumsum(ev / ev.sum())[:15] * 100, ls=ls, color=col,
               marker="o", ms=3, label=f"{lab} (rango ef. {geo.loc[name, 'eff_rank']:.1f})")
    a.set_xlabel("número de componentes principales")
    a.set_ylabel("varianza acumulada (%)")
    a.set_title("(a) Espectro PCA: con h0-pi-norm, 1–3 direcciones lo llevan todo")
    a.legend(fontsize=7, loc="lower right")
    a.set_ylim(0, 102)

    names = [s[0] for s in SHOW] + ["Baseline_sup"]
    labs = [s[1] for s in SHOW] + ["Baseline"]
    cols = [s[2] for s in SHOW] + [FAMILY["Baseline"]]
    y = np.arange(len(names))[::-1]
    for yy, n, c in zip(y, names, cols, strict=True):
        real, null = geo.loc[n, "median_death"], geo.loc[n, "null_median_death"]
        b.plot([null, real], [yy, yy], color=c, lw=1.2)
        b.plot(null, yy, "o", ms=7, markerfacecolor="white", markeredgecolor=c)
        b.plot(real, yy, "o", ms=7, color=c)
    b.set_yticks(y, labs)
    b.set_xlabel("mediana de las muertes H0 normalizadas (lotes de 64, test)")
    b.set_title("(b) Nube real (●) frente a una gaussiana con su covarianza (○)")
    b.grid(axis="y", visible=False)
    b.set_xlim(0, 0.75)
    fig.tight_layout()
    fig.savefig(out / "fig4_dimension.png")
    plt.close(fig)


def scatter_grid(clouds, embed, title, fname, out: Path):
    y = clouds["Teacher"]["labels"]
    idx = np.random.default_rng(0).choice(len(y), 2500, replace=False)
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
    for ax, (name, lab, _) in zip(axes.ravel(), SHOW, strict=True):
        Z = embed(clouds[name]["pair_2"].astype(np.float64)[idx])
        ax.scatter(Z[:, 0], Z[:, 1], c=[cmap(i) for i in y[idx]], s=3, alpha=0.7, lw=0)
        ax.set_title(lab, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(GRIDC)
    handles = [Line2D([], [], ls="none", marker="o", ms=5, color=cmap(i)) for i in range(10)]
    fig.legend(handles, CLASSES, loc="lower center", ncols=10, fontsize=8)
    fig.suptitle(title, fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out / fname)
    plt.close(fig)


def pca2(X):
    Xc = X - X.mean(0)
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ vt[:2].T


def fig_barcodes(clouds, out: Path, batch_index: int = 0):
    y = clouds["Teacher"]["labels"]
    b = slice(batch_index * BATCH, (batch_index + 1) * BATCH)
    fig, axes = plt.subplots(1, len(SHOW), figsize=(12, 4.6), sharey=True)
    same_c, diff_c = "#2b2b2b", "#c4c4c4"  # lightness only: no clash with the loss colours
    for ax, (name, lab, _) in zip(axes, SHOW, strict=True):
        lab = lab.replace(" · sin etiquetas", "\nsin etiquetas").replace("KD+Top · ", "KD+Top\n")
        lab = lab if "\n" in lab else lab + "\n"
        i, j, w = batch_mst(clouds[name]["pair_2"][b])
        order = np.argsort(w)
        same = y[b][i] == y[b][j]
        for k, e in enumerate(order):
            ax.barh(k, w[e], height=0.75, color=same_c if same[e] else diff_c, lw=0)
        short = order[:-9]
        ax.set_title(f"{lab}\ncortas misma clase: {same[short].mean()*100:.0f} %", fontsize=8)
        ax.axhline(len(order) - 9 - 0.5, color=INK2, lw=0.6, ls=":")
        ax.set_xlim(0, 1.6)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("muerte (normalizada)")
    axes[0].set_ylabel("barras H0 = aristas del MST, ordenadas\n(sobre la línea: las 9 más largas)")
    axes[0].set_yticks([])
    fig.legend(
        [Line2D([], [], color=same_c, lw=6), Line2D([], [], color=diff_c, lw=6)],
        ["une dos imágenes de la misma clase", "une clases distintas"],
        loc="lower center", ncols=2, fontsize=8,
    )
    fig.suptitle(f"Código de barras H0 de un mismo lote de 64 imágenes de test (lote {batch_index})",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(out / "fig6_codigos_de_barras.png")
    plt.close(fig)


def fig_pi(clouds, calib: dict, out: Path):
    sigma, pi_max, bins, rmax = calib["sigma"], calib["pi_max"], calib["bins"], calib["range_max"]
    centres = (np.arange(bins) + 0.5) * rmax / bins
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for name, lab, col in SHOW:
        X = clouds[name]["pair_2"]
        imgs = []
        for b in batches(len(X)):
            w = batch_mst(X[b])[2]
            g = np.exp(-0.5 * ((centres[None] - w[:, None]) / sigma) ** 2)
            imgs.append((w[:, None] * g).sum(0) / pi_max)
        ls = "--" if name.endswith("_free") else "-"
        lw = 2.6 if name == "Teacher" else 1.4
        ax.plot(centres, np.mean(imgs, 0), ls=ls, color=col, lw=lw, label=lab)
    ax.set_xlim(0, 1.2)
    ax.set_xlabel("persistencia (muerte normalizada)")
    ax.set_ylabel("imagen de persistencia H0 (media de lotes)")
    ax.set_title("Imagen de persistencia H0 del último par: la que ve h0-pi-norm")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig7_imagenes_persistencia.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--clouds", required=True, help="folder where topkd_clouds_s0.tgz was extracted")
    p.add_argument("--no-umap", action="store_true")
    args = p.parse_args()
    out = GRID / "figures"
    out.mkdir(exist_ok=True)

    runs = pd.read_csv(GRID / "runs.csv")
    probe_ref = pd.read_csv(GRID / "probe_reference.csv")
    teacher = pd.read_csv(GRID / "reference_class_structure.csv").set_index("pair").loc[2]
    metrics = []
    for d in sorted(glob.glob(str(GRID / "runs" / "*"))):
        cfg, seed = os.path.basename(d).rsplit("_s", 1)
        m = pd.read_csv(f"{d}/metrics.csv")
        m["config"], m["seed"] = cfg, int(seed)
        metrics.append(m)
    metrics = pd.concat(metrics)
    calib = json.loads((GRID / "runs" / "Baseline_sup_s0" / "config.json").read_text())[
        "pi_calibration"
    ][2]

    fig_accuracy(runs, probe_ref, out)
    metrics = metrics.merge(
        runs.groupby("config")[["w_kd", "w_top"]].first(), left_on="config", right_index=True
    )
    fig_curves(metrics, out)
    fig_per_model(metrics, out)
    fig_tradeoff(runs, teacher, out)

    clouds = load_clouds(args.clouds)
    geo = geometry_table(clouds)
    geo.round(4).to_csv(GRID / "analysis" / "geometry_pair2_s0.csv")
    fig_dimension(clouds, geo, out)
    scatter_grid(clouds, pca2, "Último par de capas, PCA a 2-D (2 500 imágenes de test, semilla 0)",
                 "fig5_pca.png", out)
    if not args.no_umap:
        import umap

        scatter_grid(
            clouds,
            lambda X: umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(X),
            "Último par de capas, UMAP (2 500 imágenes de test, semilla 0)",
            "fig5_umap.png",
            out,
        )
    fig_barcodes(clouds, out)
    fig_pi(clouds, calib, out)
    print(f"wrote {out} and {GRID / 'analysis' / 'geometry_pair2_s0.csv'}")


if __name__ == "__main__":
    main()
