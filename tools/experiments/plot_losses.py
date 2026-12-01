# CloudLabeller — photogrammetric reconstruction and bidirectional 2D <-> 3D
# point-cloud labelling with U-Net label propagation.
# Copyright (C) 2026 Ítalo Gomes Gonçalves
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the
# Free Software Foundation, either version 3 of the License, or (at your
# option) any later version.
#
# This program is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
# Public License for more details.
#
# You should have received a copy of the GNU General Public License along
# with this program. If not, see <https://www.gnu.org/licenses/>.
#
# Commercial licensing: this program is also available under a separate
# commercial license from the author — see README.md.

"""Figures of ``compare_losses.py``'s results, written next to them.

    python tools/experiments/plot_losses.py OUT [--class-names A,B,...]

``scores.png``: mean IoU and mean recall per loss, each split a dot.
``iou_per_class.png``: IoU per Class, pooled over the splits.
``curves.png``: each run's validation loss per epoch, its best epoch marked.
``predictions_<photo>.png``: when ``OUT/predictions/`` exists, each saved
validation photo with its painted labels and every loss' prediction.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

sys.path.insert(0, str(Path(__file__).parent))
from compare_losses import CONFIGS, configs_of, scores


def plot_scores(results: list[dict], out: Path) -> None:
    configs = configs_of(results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, metric, title in zip(axes, ("mean_iou", "mean_recall"), ("Mean IoU", "Mean recall")):
        for x, c in enumerate(configs):
            v = [r["scores"][metric] for r in results if r["config"] == c]
            ax.bar(x, np.mean(v), color="#4C72B0", alpha=0.8)
            ax.scatter(np.full(len(v), x), v, color="black", s=14, zorder=3)
        ax.set_xticks(range(len(configs)), configs, rotation=30, ha="right")
        ax.set_title(title + " on held-out photos (bar: mean, dots: runs)")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out / "scores.png", dpi=130)


def plot_iou_per_class(results: list[dict], names: list[str], out: Path) -> None:
    configs = configs_of(results)
    iou = np.array([[np.nan if v is None else v for v in scores(
        sum(np.array(r["confusion"]) for r in results if r["config"] == c))["iou"]]
        for c in configs])
    fig, ax = plt.subplots(figsize=(1 + 0.8 * len(names), 0.6 + 0.5 * len(configs)))
    im = ax.imshow(iou, cmap="viridis", vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(iou):
        if not np.isnan(v):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="black" if v > 0.6 else "white", fontsize=8)
    ax.set_xticks(range(len(names)), names)
    ax.set_yticks(range(len(configs)), configs)
    ax.set_title("IoU per Class, pooled over the splits")
    fig.colorbar(im, ax=ax, fraction=0.03)
    fig.tight_layout()
    fig.savefig(out / "iou_per_class.png", dpi=130)


def plot_curves(results: list[dict], out: Path) -> None:
    runs = [r for r in results if "+flip" not in r["config"] and "val_loss" in r["history"]]
    configs = list(dict.fromkeys(r["config"] for r in runs))
    colours = dict(zip(configs, plt.get_cmap("tab10").colors))
    fig, ax = plt.subplots(figsize=(7, 4))
    for r in runs:
        v = r["history"]["val_loss"]
        best = r["outcome"]["best_epoch"]
        ax.plot(range(1, len(v) + 1), v, color=colours[r["config"]], alpha=0.8,
                label=f"{r['config']} split {r['split']}")
        ax.plot(best + 1, v[best], "o", color=colours[r["config"]])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss (held-out photos' Tiles)")
    ax.set_title("Validation loss per epoch; dot: the epoch kept")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=130)


def plot_predictions(out: Path, names: list[str]) -> None:
    folder = out / "predictions"
    runs = sorted(folder.glob("*.npz"), key=lambda p: list(CONFIGS).index(p.stem.rsplit("_", 1)[0]))
    if not runs:
        return
    photos = np.load(out / "photos.npz", allow_pickle=True)
    index = {str(n): i for i, n in enumerate(photos["names"])}
    preds = {p.stem: np.load(p) for p in runs}
    k = len(names)
    # 10 categorical colours, then grey for unlabelled
    cmap = ListedColormap([*plt.get_cmap("tab10").colors[:k], (0.15, 0.15, 0.15)])
    first = next(iter(preds.values()))
    for photo in first.files:
        i = index[photo]
        rgb = photos["x"][i][..., :3]
        truth = photos["y"][i].astype(int)
        panels = [("photo", None), ("painted labels", truth)] + [
            (run, preds[run][photo]) for run in preds]
        fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.3))
        for ax, (title, lab) in zip(axes, panels):
            if lab is None:
                ax.imshow(rgb)
            else:
                ax.imshow(np.where(lab < 0, k, lab), cmap=cmap, vmin=-0.5, vmax=k + 0.5,
                          interpolation="nearest")
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(c)) for c in range(k + 1)]
        fig.legend(handles, [*names, "unlabelled"], loc="lower center", ncol=k + 1, fontsize=8)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(out / f"predictions_{Path(photo).stem}.png", dpi=110)
        plt.close(fig)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="plot_losses")
    p.add_argument("out")
    p.add_argument("--class-names", default="")
    p.add_argument("--results", default="losses.json", help="the results file in OUT")
    a = p.parse_args(argv[1:])
    out = Path(a.out)
    results = json.loads((out / a.results).read_text())
    k = len(results[0]["confusion"])
    names = a.class_names.split(",") if a.class_names else [str(c) for c in range(k)]
    plot_scores(results, out)
    plot_iou_per_class(results, names, out)
    plot_curves(results, out)
    plot_predictions(out, names)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
