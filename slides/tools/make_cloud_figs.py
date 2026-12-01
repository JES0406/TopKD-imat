"""Figures for slide ahumada-03: a CIFAR-10 collage and the Teacher's three latent clouds (UMAP).

Usage (from the repo root; downloads CIFAR-10 to <cifar_root> if missing):
  uv run --with umap-learn --with matplotlib python slides/tools/make_cloud_figs.py <cifar_root>

Writes slides/figs/cifar_collage.png and slides/figs/umap_par{1,2,3}.png. The clouds are the
Teacher's (ResNet-56) global-average-pooled stage outputs (R^16, R^32, R^64) for 1000 test
images (100 per class, seed 0), projected to 2-D with UMAP for display only.
"""

import pathlib
import sys

import matplotlib
import numpy as np
import torch
import umap
from torchvision import datasets, transforms

from topkd_imat.models import INPUT_NORMALIZATION
from topkd_imat.models.build import build_teacher

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIGS = pathlib.Path(__file__).resolve().parents[1] / "figs"
PER_CLASS = 100
# Ten distinguishable hues for the ten CIFAR-10 classes (illustration only).
COLORS = [
    "#2a6f97",
    "#b8452f",
    "#16857a",
    "#7a4e9e",
    "#a0662a",
    "#c2457a",
    "#5c6b73",
    "#7d9a2f",
    "#d08c1f",
    "#3f8fd0",
]


def main(root: str) -> None:
    raw = datasets.CIFAR10(root, train=False, download=True)
    labels = np.array(raw.targets)
    rng = np.random.default_rng(0)
    idx = np.concatenate(
        [rng.choice(np.where(labels == c)[0], PER_CLASS, replace=False) for c in range(10)]
    )

    # collage: 3 rows x 6 images, upscaled with nearest neighbour
    pick = idx[rng.choice(len(idx), 18, replace=False)]
    tiles = [np.asarray(raw[i][0]) for i in pick]
    rows = [np.concatenate(tiles[r * 6 : (r + 1) * 6], axis=1) for r in range(3)]
    grid = np.concatenate(rows, axis=0).repeat(4, axis=0).repeat(4, axis=1)
    plt.imsave(FIGS / "cifar_collage.png", grid)

    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(*INPUT_NORMALIZATION)])
    x = torch.stack([norm(raw[i][0]) for i in idx])
    teacher = build_teacher(progress=False)
    with torch.no_grad():
        _, clouds = teacher(x)
    y = labels[idx]
    for k, cloud in enumerate(clouds, start=1):
        emb = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=0).fit_transform(cloud.numpy())
        fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=200)
        ax.scatter(emb[:, 0], emb[:, 1], c=[COLORS[c] for c in y], s=4, linewidths=0, alpha=0.85)
        ax.set_axis_off()
        fig.savefig(
            FIGS / f"umap_par{k}.png", transparent=True, bbox_inches="tight", pad_inches=0.02
        )
        plt.close(fig)
    print("wrote", sorted(p.name for p in FIGS.glob("*") if p.stem.startswith(("umap", "cifar"))))


if __name__ == "__main__":
    main(sys.argv[1])
