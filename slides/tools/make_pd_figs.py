"""Figures for slide ahumada-04: the H0 persistence diagram and 1-D persistence image of a real cloud.

Usage (from the repo root; downloads CIFAR-10 to <cifar_root> if missing):
  uv run --with matplotlib python slides/tools/make_pd_figs.py <cifar_root>

Writes slides/figs/pd_par3.png and slides/figs/pi_par3.png. The cloud is the one drawn in
slides/figs/umap_par3.png (make_cloud_figs.py): the Teacher's (ResNet-56) last-stage output
(R^64) for the same 1000 test images (100 per class, seed 0). Its H0 deaths and 1-D persistence
image are computed in R^64 with the project's code (topkd_imat.topology.h0: distances divided by
their mean, persistence-weighted Gaussians, 100 bins); the grid spans the observed deaths.
"""

import pathlib
import sys

import matplotlib
import numpy as np
import torch
from matplotlib import font_manager
from torchvision import datasets, transforms

from topkd_imat.models import INPUT_NORMALIZATION
from topkd_imat.models.build import build_teacher
from topkd_imat.topology.h0 import h0_deaths, persistence_image_1d

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLIDES = pathlib.Path(__file__).resolve().parents[1]
FIGS = SLIDES / "figs"
PER_CLASS = 100
INK, ACCENT, MUTED, GRID = "#1d2b36", "#2a6f97", "#6b7780", "#dcd8cf"


def style() -> None:
    for f in (SLIDES / "fonts").glob("FiraSans-*.ttf"):
        font_manager.fontManager.addfont(str(f))
    plt.rcParams.update(
        {
            "font.family": "Fira Sans",
            "font.size": 11,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def teacher_cloud(root: str) -> torch.Tensor:
    raw = datasets.CIFAR10(root, train=False, download=True)
    labels = np.array(raw.targets)
    rng = np.random.default_rng(0)  # same draw as make_cloud_figs.py
    idx = np.concatenate(
        [rng.choice(np.where(labels == c)[0], PER_CLASS, replace=False) for c in range(10)]
    )
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*INPUT_NORMALIZATION)])
    x = torch.stack([norm(raw[i][0]) for i in idx])
    with torch.no_grad():
        _, clouds = build_teacher(progress=False)(x)
    return clouds[2].double()


def main(root: str) -> None:
    style()
    deaths = h0_deaths(teacher_cloud(root)).numpy()
    top = 1.08 * deaths.max()

    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=200)
    ax.plot([0, top], [0, top], color=GRID, lw=1)
    ax.scatter(np.zeros_like(deaths), deaths, s=9, color=ACCENT, alpha=0.35, linewidths=0)
    ax.set(xlim=(-0.03 * top, top), ylim=(0, top), xlabel="nacimiento", ylabel="muerte")
    ax.set_aspect("equal")
    fig.savefig(FIGS / "pd_par3.png", transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    pi = persistence_image_1d(torch.from_numpy(deaths), top).numpy()
    fig, ax = plt.subplots(figsize=(3.6, 1.0), dpi=200)
    ax.imshow(pi[None, :], aspect="auto", cmap="Blues", extent=(0, top, 0, 1))
    ax.set(yticks=[], xlabel="persistencia")
    ax.spines["left"].set_visible(False)
    fig.savefig(FIGS / "pi_par3.png", transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"{len(deaths)} deaths, max {deaths.max():.3f}; wrote pd_par3.png, pi_par3.png")


if __name__ == "__main__":
    main(sys.argv[1])
