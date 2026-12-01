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

"""Training losses for the U-Net, all of which skip unlabelled pixels.

Every loss takes ``y_true`` (B, H, W) int class ids, with −1 unlabelled;
``y_pred`` (B, H, W, K) softmax probabilities; and an optional
``sample_weight``, either (B, 1, 1) per Tile or (B, H, W) per pixel (the
label sources' weights, ``tile_dataset.make_dataset``). Unlabelled pixels
weigh nothing, in the loss and in its normalisation.

``cross_entropy``
    the mean of −log p(true class), weighted.
``focal``
    cross-entropy scaled by (1 − p)^γ, so pixels the network already gets
    right count less (Lin et al. 2017, γ = 2).
``dice``
    1 − the soft Dice score averaged over the Classes present in the batch:
    each Class counts the same, however few its pixels.
``cross_entropy_dice``
    the sum of the two: cross-entropy's per-pixel gradient with Dice's
    balance between Classes.

With ``class_weights`` (:func:`class_weights`), a pixel's cross-entropy (or
focal) term is weighted by its Class too. Dice is balanced between Classes
already and ignores them.

TensorFlow is imported only when a loss is made, so the Engine can import
this module for :data:`LOSSES` and :func:`class_weights`.
"""

from __future__ import annotations

import numpy as np

from cloudlabeller.core.label_schema import UNLABELLED_ID

#: The losses ``ModelSpec.loss`` can name.
LOSSES = ("cross_entropy", "focal", "dice", "cross_entropy_dice")

#: Focal loss' focusing exponent γ.
FOCAL_GAMMA = 2.0

#: Inverse-frequency weights are capped at this many times the mean, so a
#: Class with a handful of pixels can't swamp the rest.
MAX_CLASS_WEIGHT = 10.0


def class_weights(counts, max_weight: float = MAX_CLASS_WEIGHT) -> np.ndarray:
    """Inverse-frequency Class weights from labelled-pixel ``counts`` (K,):
    ``n / (K' · n_c)`` over the K' Classes that have pixels, so the weights
    average to 1 over the labelled pixels, then capped at ``max_weight``.
    A Class without pixels gets 1 (it weighs nothing anyway). (K,) float32."""
    counts = np.asarray(counts, np.float64)
    present = counts > 0
    w = np.ones(counts.shape, np.float64)
    if present.any():
        w[present] = counts[present].sum() / (present.sum() * counts[present])
    return np.minimum(w, max_weight).astype(np.float32)


def label_counts(masks, n_classes: int) -> np.ndarray:
    """Labelled pixels per Class over ``masks`` (each (H, W) int, −1
    unlabelled): (n_classes,) int64."""
    total = np.zeros(n_classes, np.int64)
    for m in masks:
        m = np.asarray(m)
        total += np.bincount(m[m != UNLABELLED_ID].ravel().astype(np.int64),
                             minlength=n_classes)[:n_classes]
    return total


def make_loss(name: str = "cross_entropy", class_weights=None):
    """The Keras loss ``name`` (one of :data:`LOSSES`), with optional
    per-Class weights (K,) for its cross-entropy term."""
    import tensorflow as tf

    if name not in LOSSES:
        raise ValueError(f"unknown loss {name!r}; expected one of {', '.join(LOSSES)}")
    cw = None if class_weights is None else tf.constant(np.asarray(class_weights, np.float32))

    class MaskedLoss(tf.keras.losses.Loss):
        # Keras' own reduction would weigh unlabelled pixels in the mean and
        # can't make a Dice score, so __call__ does all of it.
        def __init__(self):
            super().__init__(name=name)

        def call(self, y_true, y_pred):                 # unused: __call__ does it all
            raise NotImplementedError

        def __call__(self, y_true, y_pred, sample_weight=None):
            y_pred = tf.cast(y_pred, tf.float32)
            k = tf.shape(y_pred)[-1]
            y = tf.cast(tf.reshape(y_true, tf.shape(y_pred)[:-1]), tf.int32)
            labelled = tf.not_equal(y, UNLABELLED_ID)
            w = tf.cast(labelled, tf.float32)
            if sample_weight is not None:
                sw = tf.cast(sample_weight, tf.float32)
                sw = tf.reshape(sw, tf.concat(
                    [tf.shape(sw), tf.ones(tf.rank(w) - tf.rank(sw), tf.int32)], 0))
                w = w * sw
            y = tf.where(labelled, y, 0)
            onehot = tf.one_hot(y, k, dtype=tf.float32)
            p = tf.clip_by_value(y_pred, 1e-7, 1.0)
            total = tf.constant(0.0)
            if name != "dice":
                p_true = tf.reduce_sum(onehot * p, axis=-1)
                term = -tf.math.log(p_true)
                if name == "focal":
                    term = term * tf.pow(1.0 - p_true, FOCAL_GAMMA)
                wt = w if cw is None else w * tf.gather(cw, y)
                total += tf.math.divide_no_nan(tf.reduce_sum(wt * term), tf.reduce_sum(wt))
            if name in ("dice", "cross_entropy_dice"):
                total += _dice(onehot, p, w)
            return total

    return MaskedLoss()


def _dice(onehot, p, w, smooth: float = 1.0):
    """1 − the soft Dice score over the batch, averaged over the Classes
    with labelled pixels in it (0 when there are none). ``w`` (B, H, W)
    already holds 0 at unlabelled pixels, so their predictions don't count."""
    import tensorflow as tf

    wk = w[..., None]
    axes = tf.range(tf.rank(p) - 1)                       # all but the Class axis
    truth = tf.reduce_sum(wk * onehot, axis=axes)
    inter = tf.reduce_sum(wk * onehot * p, axis=axes)
    guess = tf.reduce_sum(wk * p, axis=axes)
    score = (2.0 * inter + smooth) / (truth + guess + smooth)
    present = tf.cast(truth > 0, tf.float32)
    return tf.math.divide_no_nan(tf.reduce_sum(present * (1.0 - score)), tf.reduce_sum(present))
