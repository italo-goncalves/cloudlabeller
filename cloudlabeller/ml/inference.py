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

"""Inference — apply the trained U-Net to photos, Tile by Tile.

``predict_photo`` cuts a photo into the model's Tiles, predicts them and
blends them (:mod:`cloudlabeller.ml.tiles`), returning the classes and the
Uncertainty at the photo's size divided by the model's shrink factor.
Predictions are stored at that size (a full-res 21 Mpx int32 mask is
~84 MB) and upscaled on demand by ``Survey.prediction_mask``.
``predict_all`` writes one ``<name>.npz`` per photo: ``labels``,
``uncertainty`` and the model's name.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

ProgressFn = Callable[[float, str], None]

#: Tiles per call to the network. They are small (256 px for the usual
#: settings), so a photo's 20-odd Tiles go in one or two calls.
BATCH = 16
#: Photos prepared ahead of the GPU (decoded, normal maps made) by as many threads.
PREFETCH = 2


def _predictor(model):
    """``x -> probabilities`` for batches of Tiles: the model called directly
    in a compiled function, without ``model.predict``'s setup on every call
    (it builds a dataset and callbacks each time). Kept on the model."""
    fn = getattr(model, "_cl_predict", None)
    if fn is None:
        import tensorflow as tf

        compiled = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

        def fn(x):
            return compiled(tf.convert_to_tensor(x, tf.float32)).numpy()
        model._cl_predict = fn
    return fn


def with_flips(predict_batch):
    """``predict_batch`` averaged with its prediction of the mirrored Tiles,
    mirrored back (test-time augmentation). A normal map's x component
    (channel 3, encoded so 0.5 is 0) turns around with the mirror."""
    def both(x):
        mirrored = x[:, :, ::-1].copy()
        if x.shape[-1] > 3:
            mirrored[..., 3] = 1.0 - mirrored[..., 3]
        flipped = np.asarray(predict_batch(mirrored))[:, :, ::-1]
        return (np.asarray(predict_batch(x)) + flipped) / 2
    return both


def predict(model, image: np.ndarray, spec, n_classes: int,
            size: tuple[int, int] | None = None, flip: bool = False
            ) -> tuple[np.ndarray, np.ndarray]:
    """One photo's (classes, Uncertainty) at its size / ``spec.shrink``.
    With ``size`` (the photo's height and width), ``image`` is already at the
    network's size (``inputs.load_small_input``). ``flip`` averages each
    Tile's prediction with its mirror image's (:func:`with_flips`)."""
    from cloudlabeller.ml.tiles import predict_photo, predict_small

    tile, overlap, shrink = int(spec.tile_size), float(spec.overlap), int(spec.shrink)
    fn = with_flips(_predictor(model)) if flip else _predictor(model)
    if size is not None:
        return predict_small(fn, image, size[0], size[1], tile, overlap,
                             shrink, n_classes, batch=BATCH)
    return predict_photo(fn, image, tile, overlap, shrink, n_classes, batch=BATCH)


def _save(path: Path, labels: np.ndarray, uncertainty: np.ndarray, model_name: str) -> None:
    np.savez_compressed(path, labels=labels.astype(np.int16), uncertainty=uncertainty,
                        model=np.array(model_name))
    path.with_name(path.name[: -len(".npz")] + ".npy").unlink(missing_ok=True)   # a 0.3.0 one


def predict_all(
    model,
    image_names: list[str],
    image_loader,                       # name -> (H, W, C) uint8, or (small, (H, W))
    out_dir: str | Path,
    spec,
    n_classes: int,
    model_name: str = "",
    progress: ProgressFn = lambda f, m: None,
    flip: bool = False,
) -> dict[str, float]:
    """Predict every photo; save ``<name>.npz``; return name -> its mean
    Uncertainty. ``flip``: test-time flips (:func:`with_flips`).

    The GPU shouldn't wait for the CPU: while it predicts one photo,
    :data:`PREFETCH` threads prepare the next ones (decoding the JPEG and
    making the normal map take longer than predicting), and another thread
    compresses and writes the results. The first photo is loaded alone, so
    whatever the loader reads lazily (the dense cloud) is read once."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, float] = {}
    total = len(image_names)
    if not total:
        return written
    with ThreadPoolExecutor(PREFETCH, thread_name_prefix="load") as loaders, \
            ThreadPoolExecutor(1, thread_name_prefix="save") as saver:
        first = image_loader(image_names[0])
        ahead = {}
        saves = []

        def ask(k: int) -> None:
            if k < total and k not in ahead:
                ahead[k] = loaders.submit(image_loader, image_names[k])

        for k in range(1, PREFETCH + 1):
            ask(k)
        for i, name in enumerate(image_names):
            image = first if i == 0 else ahead.pop(i).result()
            ask(i + PREFETCH)
            if image is None:                      # a normals model, no normals here
                progress((i + 1) / total, f"Skipped {name}: no normals ({i + 1}/{total})")
                continue
            size = None
            if isinstance(image, tuple):           # already at the network's size
                image, size = image
            labels, uncertainty = predict(model, image, spec, n_classes, size=size, flip=flip)
            del image
            saves.append(saver.submit(_save, out_dir / f"{name}.npz", labels, uncertainty,
                                      model_name))
            written[name] = float(np.mean(uncertainty, dtype=np.float64))
            progress((i + 1) / total, f"Predicted {name} ({i + 1}/{total})")
        for f in saves:
            f.result()                             # a failed write fails the Job
    return written
