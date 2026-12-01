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

"""Experiment: colour and warp augmentation, and test-time flips, compared.

Same set-up as ``compare_losses.py`` (Tiles of the painted photos at 1/8,
split by whole photos, validation photos predicted whole and scored on their
labelled pixels), with balanced cross-entropy throughout, and two changes:

* TensorFlow runs deterministically (``enable_op_determinism``) and the
  training data is seeded, so a run repeats exactly and two configs on the
  same split and seed differ only by what they switch on.
* Each model is scored twice, without and with test-time flips
  (``inference.with_flips``), as configs ``<name>`` and ``<name>+flip``.

``--repeats 2`` trains the baseline again with another seed on every split,
which measures how much scores move from the seed alone. ``--epochs`` caps
training at that many epochs instead of ``--steps``, so early stopping
(``--patience``) decides when a run ends.

When ``progress_page`` (a live progress page, outside this repo) is on the
import path, the run writes ``OUT/progress.json`` and ``progress.html``: one
step per training run, the latest epoch as its metrics. A NaN loss stops it.

    PYTHONPATH=<repo> python tools/experiments/compare_augmentations.py PROJECT OUT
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
from compare_losses import confusion, scores, summary

#: name -> (colour jitter, warp)
CONFIGS = {"base": (False, False), "colour": (True, False), "warp": (False, True),
           "colour_warp": (True, True)}
RGB = [0, 1, 2]


class NoProgress:
    """Stands in for ``progress_page.Progress`` when it isn't importable."""

    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n: int = 1, **metrics) -> None:
        pass


def run(photos: dict, config: str, split: int, seed: int, a, page) -> list[dict]:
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
    colour, warp = CONFIGS[config]
    spec = ModelSpec(tile_size=tile, shrink=1, overlap=a.overlap, channels=a.channels,
                     blocks=a.blocks, dropout=a.dropout, filter_size=a.filter_size,
                     loss="cross_entropy", balance_classes=True)
    weights = class_weights(label_counts((s.mask for s in train_set.samples), k))
    tf.keras.utils.set_random_seed(seed)
    model = build_model_from_spec(spec, k, in_channels=3, class_weights=weights)
    label = f"{config} split {split} seed {seed}"

    def progress(f, m=""):
        print(f"  [{label}] {m}", flush=True)
        if m.startswith("epoch"):
            page.update(0, run=label, epoch=m)
            if "nan" in m.lower():
                raise FloatingPointError(f"{label}: NaN in {m}")

    t0 = time.perf_counter()
    _, history, outcome = trainer.train(
        model, train_set, val_set, steps=None if a.epochs else a.steps, epochs=a.epochs,
        batch_size=a.batch_size, augment_rolls=a.rolls, patience=a.patience, seed=seed,
        colour=colour, warp_tiles=warp, progress=progress)
    minutes = (time.perf_counter() - t0) / 60
    out = []
    for flip in (False, True):
        cm = np.zeros((k, k), np.int64)
        for i in val:
            rgb = np.ascontiguousarray(photos["x"][i][..., RGB])
            labels, _ = inference.predict(model, rgb, spec, k, flip=flip)
            cm += confusion(photos["y"][i].astype(np.int64), labels.astype(np.int64), k)
        out.append({"config": config + ("+flip" if flip else ""), "split": split, "seed": seed,
                    "minutes": minutes, "outcome": outcome, "history": history,
                    "confusion": cm.tolist(), "scores": scores(cm)})
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="compare_augmentations")
    p.add_argument("project")
    p.add_argument("out")
    p.add_argument("--reduce", type=int, default=8)
    p.add_argument("--scales", type=float, nargs=2, default=[0.1, 0.5])
    p.add_argument("--tile", type=int, default=2048)
    p.add_argument("--overlap", type=float, default=0.35)
    p.add_argument("--min-labelled", type=float, default=0.05)
    p.add_argument("--val-fraction", type=float, default=0.25)
    p.add_argument("--splits", type=int, default=3)
    p.add_argument("--repeats", type=int, default=2, help="seeds for the baseline")
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--epochs", type=int, default=None, help="cap epochs instead of steps")
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--rolls", type=int, default=5)
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--filter-size", type=int, default=5)
    p.add_argument("--configs", default=",".join(CONFIGS))
    p.add_argument("--class-names", default="")
    p.add_argument("--no-determinism", action="store_true",
                   help="let TensorFlow pick its fastest kernels (runs won't repeat exactly)")
    a = p.parse_args(argv[1:])

    import tensorflow as tf

    if not a.no_determinism:
        tf.config.experimental.enable_op_determinism()
    out = Path(a.out)
    photos = prepare(Path(a.project), out, a.reduce, a.scales)
    k = int(photos["n_classes"])
    names = a.class_names.split(",") if a.class_names else [str(c) for c in range(k)]

    results_path = out / "augmentations.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(r["config"], r["split"], r["seed"]) for r in results}
    plan = [(c, s, s) for s in range(a.splits) for c in a.configs.split(",")]
    plan += [("base", s, 100 * r + s) for r in range(1, a.repeats) for s in range(a.splits)]
    todo = [p for p in plan if p not in done]
    try:
        from progress_page import Progress
    except ImportError:
        Progress = NoProgress
    with Progress(total=max(1, len(todo)), title=f"Augmentation runs ({out.name})",
                  out_dir=out) as page:
        for config, split, seed in todo:
            rs = run(photos, config, split, seed, a, page)
            results += rs
            results_path.write_text(json.dumps(results, indent=1))
            for r in rs:
                s = r["scores"]
                print(f"RESULT {r['config']} split {split} seed {seed}: best epoch "
                      f"{r['outcome']['best_epoch'] + 1} of {r['outcome']['epochs_run']}, "
                      f"accuracy {s['accuracy']:.3f}, mean IoU {s['mean_iou']:.3f}, "
                      f"mean recall {s['mean_recall']:.3f} ({r['minutes']:.1f} min)",
                      flush=True)
            page.update(1, run=f"{config} split {split} seed {seed}",
                        mean_iou=round(rs[0]["scores"]["mean_iou"], 3),
                        best_epoch=rs[0]["outcome"]["best_epoch"] + 1,
                        epochs_run=rs[0]["outcome"]["epochs_run"])
    table = summary(results, names)
    (out / "augmentations.md").write_text(table + "\n", encoding="utf-8")
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
