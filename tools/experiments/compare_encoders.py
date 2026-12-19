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

"""Experiment: the U-Net against U-Nets on pretrained encoders (``ml/encoders.py``).

Same data and scoring as ``compare_augmentations.py`` (Tiles of the painted
photos at 1/8, split by whole photos, held-out photos predicted whole and
scored on their labelled pixels, without and with test-time flips), all with
balanced cross-entropy and warp augmentation, at the same batch size.

* ``unet``: the user's U-Net from the spec, one phase at 1e-4.
* a pretrained encoder: ``trainer.train_pretrained``, the app's two phases
  (the decoder with the encoder frozen, ``--frozen-epochs`` at most, then
  everything at ``--fine-tune-lr``, ``--epochs`` at most).

The pretrained weights download once, to ``~/.keras/models``. The photos
come from a 0.4.0-layout Project (:func:`load_photos`, read only).

    PYTHONPATH=<repo> python tools/experiments/compare_encoders.py PROJECT OUT
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from colmap_maps_as_features import tiles_of
from compare_augmentations import NoProgress
from compare_losses import confusion, scores, summary

CONFIGS = ("unet", "mobilenetv2", "efficientnetb0", "resnet50")
RGB = [0, 1, 2]


def load_photos(project: Path, out: Path, reduce: int) -> dict:
    """The first Survey's painted photos (status "user") at 1/``reduce``:
    RGB by area, labels by sampling each block's centre pixel. Cached in
    ``out/photos.npz``; nothing is written in the Project."""
    cache = out / "photos.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as d:
            return {k: d[k] for k in d.files}
    from PIL import Image

    manifest = json.loads((project / "project.json").read_text(encoding="utf-8"))
    survey = min((project / "surveys").iterdir())
    status = json.loads((survey / "survey.json").read_text(encoding="utf-8"))["image_status"]
    names = sorted(n for n, s in status.items()
                   if s == "user" and (survey / "masks" / f"{n}.npy").exists())
    xs, ys = [], []
    for k, name in enumerate(names):
        mask = np.load(survey / "masks" / f"{name}.npy")
        h, w = mask.shape[0] // reduce, mask.shape[1] // reduce
        with Image.open(survey / "images" / name) as im:
            xs.append(np.asarray(im.convert("RGB").resize((w, h), Image.BOX)))
        ys.append(mask[reduce // 2::reduce, reduce // 2::reduce][:h, :w].astype(np.int16))
        print(f"{k + 1}/{len(names)} {name}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {"names": np.array(names), "x": np.stack(xs), "y": np.stack(ys),
              "n_classes": np.array(len(manifest["schema"]["classes"]))}
    np.savez(cache, **arrays)
    return arrays


def run(photos: dict, config: str, split: int, seed: int, a, page) -> list[dict]:
    import tensorflow as tf

    from cloudlabeller.ml import inference, trainer
    from cloudlabeller.ml.encoders import build_encoder_unet
    from cloudlabeller.ml.losses import class_weights, label_counts
    from cloudlabeller.ml.model_spec import ModelSpec
    from cloudlabeller.ml.unet import build_model_from_spec, loss_from_spec

    k = int(photos["n_classes"])
    n = len(photos["names"])
    order = np.random.default_rng(split).permutation(n)
    val = sorted(order[:max(1, round(n * a.val_fraction))].tolist())
    train = sorted(order[len(val):].tolist())
    tile = a.tile // a.reduce
    train_set = tiles_of(photos, train, RGB, tile, a.overlap, a.min_labelled)
    val_set = tiles_of(photos, val, RGB, tile, a.overlap, a.min_labelled)
    spec = ModelSpec(tile_size=tile, shrink=1, overlap=a.overlap, channels=a.channels,
                     blocks=a.blocks, dropout=a.dropout, filter_size=a.filter_size,
                     loss="cross_entropy", balance_classes=True)
    weights = class_weights(label_counts((s.mask for s in train_set.samples), k))
    loss = loss_from_spec(spec, weights)
    tf.keras.utils.set_random_seed(seed)
    label = f"{config} split {split} seed {seed}"

    def progress(f, m=""):
        print(f"  [{label}] {m}", flush=True)
        if "epoch " in m:
            page.update(0, run=label, epoch=m)
            if "nan" in m.lower():
                raise FloatingPointError(f"{label}: NaN in {m}")

    common = {"batch_size": a.batch_size, "augment_rolls": a.rolls, "seed": seed,
              "warp_tiles": True, "progress": progress}
    t0 = time.perf_counter()
    if config == "unet":
        model = build_model_from_spec(spec, k, in_channels=3, class_weights=weights)
        model, history, outcome = trainer.train(model, train_set, val_set, epochs=a.epochs,
                                                patience=a.patience, **common)
        phases = [outcome]
    else:
        model = build_encoder_unet(config, k, tile, channels=a.channels, dropout=a.dropout,
                                   filter_size=a.filter_size)
        model, history, outcome = trainer.train_pretrained(
            model, loss, train_set, val_set, frozen_epochs=a.frozen_epochs,
            fine_tune_lr=a.fine_tune_lr, epochs=a.epochs, patience=a.patience, **common)
        phases = [outcome]
    minutes = (time.perf_counter() - t0) / 60
    out = []
    for flip in (False, True):
        cm = np.zeros((k, k), np.int64)
        for i in val:
            rgb = np.ascontiguousarray(photos["x"][i][..., RGB])
            labels, _ = inference.predict(model, rgb, spec, k, flip=flip)
            cm += confusion(photos["y"][i].astype(np.int64), labels.astype(np.int64), k)
        out.append({"config": config + ("+flip" if flip else ""), "split": split, "seed": seed,
                    "minutes": minutes, "outcome": outcome, "phases": phases,
                    "history": history, "params": int(model.count_params()),
                    "confusion": cm.tolist(), "scores": scores(cm)})
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="compare_encoders")
    p.add_argument("project")
    p.add_argument("out")
    p.add_argument("--reduce", type=int, default=8)
    p.add_argument("--tile", type=int, default=2048)
    p.add_argument("--overlap", type=float, default=0.35)
    p.add_argument("--min-labelled", type=float, default=0.05)
    p.add_argument("--val-fraction", type=float, default=0.25)
    p.add_argument("--splits", type=int, default=3)
    p.add_argument("--epochs", type=int, default=60, help="at most, the U-Net and phase 2")
    p.add_argument("--frozen-epochs", type=int, default=20, help="at most, phase 1")
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--fine-tune-lr", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--rolls", type=int, default=5)
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--filter-size", type=int, default=5)
    p.add_argument("--configs", default="unet,mobilenetv2,efficientnetb0")
    p.add_argument("--class-names", default="")
    a = p.parse_args(argv[1:])

    out = Path(a.out)
    photos = load_photos(Path(a.project), out, a.reduce)
    k = int(photos["n_classes"])
    names = a.class_names.split(",") if a.class_names else [str(c) for c in range(k)]

    results_path = out / "encoders.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(r["config"], r["split"], r["seed"]) for r in results}
    configs = a.configs.split(",")
    unknown = set(configs) - set(CONFIGS)
    if unknown:
        p.error(f"unknown configs {sorted(unknown)}")
    todo = [(c, s, s) for s in range(a.splits) for c in configs if (c, s, s) not in done]
    try:
        from progress_page import Progress
    except ImportError:
        Progress = NoProgress
    with Progress(total=max(1, len(todo)), title=f"Encoder runs ({out.name})",
                  out_dir=out) as page:
        for config, split, seed in todo:
            rs = run(photos, config, split, seed, a, page)
            results += rs
            results_path.write_text(json.dumps(results, indent=1))
            for r in rs:
                s = r["scores"]
                print(f"RESULT {r['config']} split {split}: best epoch "
                      f"{r['outcome']['best_epoch'] + 1} of {r['outcome']['epochs_run']}, "
                      f"accuracy {s['accuracy']:.3f}, mean IoU {s['mean_iou']:.3f}, "
                      f"mean recall {s['mean_recall']:.3f} ({r['minutes']:.1f} min, "
                      f"{r['params']:,} parameters)", flush=True)
            page.update(1, run=f"{config} split {split}",
                        mean_iou=round(rs[0]["scores"]["mean_iou"], 3),
                        best_epoch=rs[0]["outcome"]["best_epoch"] + 1,
                        epochs_run=rs[0]["outcome"]["epochs_run"])
    table = summary(results, names)
    (out / "encoders.md").write_text(table + "\n", encoding="utf-8")
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
