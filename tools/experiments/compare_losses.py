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

"""Experiment: the training losses of ``ml/losses.py``, compared.

Every loss trains the same U-Net on the same Tiles of the user-painted
photos, split by whole photos; each split seed trains every loss (a paired
comparison). The validation photos are then predicted whole, through the
app's own Tile blending (``ml.inference.predict``), and scored on their
labelled pixels: accuracy, mean IoU and recall over the Classes, and IoU per
Class. Validation losses aren't compared: each loss measures something else.

The photos come from ``colmap_maps_as_features.py``'s cache (``photos.npz``:
the painted photos at 1/8 of their size, RGB in channels 0-2), which it
makes from a 0.3.0-layout Project when it isn't there. Nothing is written
in the Project.

    PYTHONPATH=<repo> python tools/experiments/compare_losses.py PROJECT OUT
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from colmap_maps_as_features import prepare, tiles_of

#: name -> (ModelSpec.loss, ModelSpec.balance_classes)
CONFIGS = {
    "ce": ("cross_entropy", False),
    "ce_balanced": ("cross_entropy", True),
    "focal": ("focal", False),
    "dice": ("dice", False),
    "ce_dice": ("cross_entropy_dice", False),
    "ce_dice_balanced": ("cross_entropy_dice", True),
}
RGB = [0, 1, 2]


def confusion(truth: np.ndarray, guess: np.ndarray, k: int) -> np.ndarray:
    """(k, k) counts of labelled pixels, rows the truth."""
    lab = truth >= 0
    return np.bincount(truth[lab].astype(np.int64) * k + guess[lab], minlength=k * k).reshape(k, k)


def scores(cm: np.ndarray) -> dict:
    """Accuracy, and mean IoU and recall over the Classes present in the truth."""
    tp = np.diag(cm).astype(float)
    truth, guess = cm.sum(1), cm.sum(0)
    present = truth > 0
    iou = np.where(present, tp / np.maximum(truth + guess - tp, 1), np.nan)
    recall = np.where(present, tp / np.maximum(truth, 1), np.nan)
    return {"accuracy": float(tp.sum() / max(cm.sum(), 1)),
            "mean_iou": float(np.nanmean(iou)), "mean_recall": float(np.nanmean(recall)),
            "iou": [None if np.isnan(v) else float(v) for v in iou]}


def run(photos: dict, config: str, split: int, a) -> dict:
    import tensorflow as tf

    from cloudlabeller.ml import inference, trainer
    from cloudlabeller.ml.losses import class_weights, label_counts
    from cloudlabeller.ml.model_spec import ModelSpec
    from cloudlabeller.ml.unet import build_model_from_spec

    k = int(photos["n_classes"])
    n = len(photos["names"])
    order = np.random.default_rng(split).permutation(n)
    val = sorted(order[:max(1, round(n * a.val_fraction))].tolist())
    train = sorted(order[len(val):].tolist())
    tile = a.tile // a.reduce
    train_set = tiles_of(photos, train, RGB, tile, a.overlap, a.min_labelled)
    val_set = tiles_of(photos, val, RGB, tile, a.overlap, a.min_labelled)
    loss, balance = CONFIGS[config]
    spec = ModelSpec(tile_size=tile, shrink=1, overlap=a.overlap, channels=a.channels,
                     blocks=a.blocks, dropout=a.dropout, filter_size=a.filter_size,
                     loss=loss, balance_classes=balance)
    weights = class_weights(label_counts((s.mask for s in train_set.samples), k))
    tf.keras.utils.set_random_seed(split)
    model = build_model_from_spec(spec, k, in_channels=3, class_weights=weights)
    t0 = time.perf_counter()
    _, history, outcome = trainer.train(
        model, train_set, val_set, steps=a.steps, batch_size=a.batch_size,
        augment_rolls=a.rolls, patience=a.patience,
        progress=lambda f, m="": print(f"  [{config} split {split}] {m}", flush=True))
    minutes = (time.perf_counter() - t0) / 60
    cm = np.zeros((k, k), np.int64)
    predicted = {}
    for i in val:
        rgb = np.ascontiguousarray(photos["x"][i][..., RGB])
        labels, _ = inference.predict(model, rgb, spec, k)
        cm += confusion(photos["y"][i].astype(np.int64), labels.astype(np.int64), k)
        predicted[str(photos["names"][i])] = labels.astype(np.int8)
    if a.save_predictions:
        folder = Path(a.out) / "predictions"
        folder.mkdir(exist_ok=True)
        np.savez_compressed(folder / f"{config}_split{split}.npz", **predicted)
    best = outcome["best_epoch"]
    return {"config": config, "loss": loss, "balance_classes": balance, "split": split,
            "val_photos": [str(photos["names"][i]) for i in val],
            "n_train": len(train_set.samples), "n_val": len(val_set.samples),
            "class_weights": weights.tolist() if balance else None,
            "minutes": minutes, "outcome": outcome,
            "best": {m: v[best] for m, v in history.items()}, "history": history,
            "confusion": cm.tolist(), "scores": scores(cm)}


def configs_of(results: list[dict]) -> list[str]:
    """The configs in ``results``, in the order they first appear."""
    return list(dict.fromkeys(r["config"] for r in results))


def summary(results: list[dict], class_names: list[str]) -> str:
    """A Markdown table of each config's scores, per split (the mean over
    its runs there) and over every run."""
    configs = configs_of(results)
    splits = sorted({r["split"] for r in results})
    lines = ["| Loss | " + " | ".join(f"split {s} acc / mIoU" for s in splits)
             + " | mean acc | mean mIoU | mean recall |",
             "|---" * (len(splits) + 4) + "|"]
    for c in configs:
        runs = [r for r in results if r["config"] == c]

        def cell(s, runs=runs):
            here = [r["scores"] for r in runs if r["split"] == s]
            if not here:
                return "—"
            return (f"{np.mean([v['accuracy'] for v in here]):.3f} / "
                    f"{np.mean([v['mean_iou'] for v in here]):.3f}")
        cells = [cell(s) for s in splits]
        mean = {m: np.mean([r["scores"][m] for r in runs])
                for m in ("accuracy", "mean_iou", "mean_recall")}
        lines.append(f"| {c} | " + " | ".join(cells) + f" | {mean['accuracy']:.3f} | "
                     f"{mean['mean_iou']:.3f} | {mean['mean_recall']:.3f} |")
    lines += ["", "IoU per Class, pooled over the splits' confusion matrices:", "",
              "| Loss | " + " | ".join(class_names) + " |", "|---" * (len(class_names) + 1) + "|"]
    for c in configs:
        cm = sum(np.array(r["confusion"]) for r in results if r["config"] == c)
        iou = scores(cm)["iou"]
        lines.append(f"| {c} | " + " | ".join("—" if v is None else f"{v:.2f}" for v in iou)
                     + " |")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="compare_losses")
    p.add_argument("project")
    p.add_argument("out")
    p.add_argument("--reduce", type=int, default=8)
    p.add_argument("--scales", type=float, nargs=2, default=[0.1, 0.5])
    p.add_argument("--tile", type=int, default=2048)
    p.add_argument("--overlap", type=float, default=0.35)
    p.add_argument("--min-labelled", type=float, default=0.05)
    p.add_argument("--val-fraction", type=float, default=0.25)
    p.add_argument("--splits", type=int, default=3)
    p.add_argument("--only-split", type=int, default=None, help="run this split seed alone")
    p.add_argument("--save-predictions", action="store_true",
                   help="write the validation photos' labels to OUT/predictions/")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--rolls", type=int, default=5)
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--filter-size", type=int, default=5)
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--class-names", default="")
    a = p.parse_args(argv[1:])
    out = Path(a.out)
    photos = prepare(Path(a.project), out, a.reduce, a.scales)
    k = int(photos["n_classes"])
    names = a.class_names.split(",") if a.class_names else [str(c) for c in range(k)]
    counts = np.bincount(photos["y"][photos["y"] >= 0].ravel().astype(np.int64), minlength=k)
    print("labelled pixels per Class: " + ", ".join(f"{c} {n:,}" for c, n in zip(names, counts)),
          flush=True)

    results_path = out / "losses.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(r["config"], r["split"]) for r in results}
    for split in range(a.splits) if a.only_split is None else [a.only_split]:
        for config in a.configs.split(","):
            if (config, split) in done:
                continue
            r = run(photos, config, split, a)
            results.append(r)
            results_path.write_text(json.dumps(results, indent=1))
            s = r["scores"]
            print(f"RESULT {config} split {split}: best epoch {r['outcome']['best_epoch'] + 1} "
                  f"of {r['outcome']['epochs_run']}, accuracy {s['accuracy']:.3f}, "
                  f"mean IoU {s['mean_iou']:.3f}, mean recall {s['mean_recall']:.3f} "
                  f"({r['minutes']:.1f} min)", flush=True)
    table = summary(results, names)
    (out / "losses.md").write_text(table + "\n", encoding="utf-8")
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
