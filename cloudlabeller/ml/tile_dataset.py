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

"""The training input pipeline: Tiles to batches with ``tf.data``.

The Tiles stay in memory once, as uint8 images and int16 masks. Each epoch a
generator hands ``tf.data`` one (Tile, augmentation) pair at a time in a fresh
random order; the augmentation, the conversion to float32 and the batching
run inside the pipeline, in parallel and a few batches ahead of the GPU. So
memory holds the Tiles plus a few batches, whatever the number of
augmentation rolls (stacking every augmented copy as float32 needed ~18x the
Tiles' size: ~125 GB for 376 drone photos).

The augmentation is the mirror/slide/gamma one of ``unet_tools``: the Tile is
joined to its mirror image into a seamless strip twice as wide, a window as
wide as the Tile slides across it (``2 * rolls`` positions, ``width / rolls``
pixels apart), and the image (not the mask) gets a random gamma,
``exp(U(-0.4, 0.4))``, per window.

Two more augmentations can be switched on (experimental): ``colour``
jitters each sample's brightness, contrast and saturation
(:func:`jitter_colour`), and ``warp_tiles`` zooms and rotates it
(:func:`warp`). Every random draw is seeded from the generator, so a
seeded dataset augments the same way however the pipeline is scheduled.

TensorFlow is imported inside the functions, so the module imports without it.
"""

from __future__ import annotations

import numpy as np

from cloudlabeller.ml.dataset_builder import TrainingSet

#: The gamma of an augmented window is exp(U(-GAMMA_LOG, GAMMA_LOG)).
GAMMA_LOG = 0.4
#: Colour jitter: brightness + U(-BRIGHTNESS, BRIGHTNESS); contrast and
#: saturation times exp(U(-x_LOG, x_LOG)), about 0.74 to 1.35. No hue
#: shift: a rock's hue is often what tells its Class.
BRIGHTNESS = 0.1
CONTRAST_LOG = 0.3
SATURATION_LOG = 0.3
#: Warp: zoom exp(U(-ZOOM_LOG, ZOOM_LOG)), about 0.74 to 1.35 (the camera's
#: distance to the face varies), and rotation U(-ROTATE, ROTATE) degrees.
ZOOM_LOG = 0.3
ROTATE = 15.0


def windows(augment_rolls: int) -> int:
    """How many samples each Tile gives per epoch."""
    return 2 * augment_rolls if augment_rolls > 0 else 1


def n_batches(n_tiles: int, augment_rolls: int, batch_size: int) -> int:
    return -(-n_tiles * windows(augment_rolls) // max(1, batch_size))


def augment(image, mask, window, rolls: int, log_gamma, weights=None):
    """Window ``window`` (0 .. 2*rolls-1) of a Tile's mirror strip.

    Per-pixel ``weights`` (H, W), when given, move with the mask and come
    back third: ``(x, y, w)``.

    ``image`` (H, W, C) float32 in [0, 1], ``mask`` (H, W); TF tensors or
    arrays. The window is shifted by ``(window + 1) * (W // rolls)`` pixels
    and the RGB raised to ``exp(log_gamma)``.

    Channels past RGB are the camera-frame normals (``ModelSpec.normals``),
    encoded so 0.5 is 0: the gamma leaves them alone, and mirroring the Tile
    left to right turns their x component around (``x -> 1 - x``)."""
    import tensorflow as tf

    width = tf.shape(image)[1]
    shift = (tf.cast(window, tf.int32) + 1) * (width // rolls)
    mirrored = tf.reverse(image, axis=[1])
    extra = image.shape[-1] is not None and image.shape[-1] > 3
    if extra:
        mirrored = tf.concat([mirrored[..., :3], 1.0 - mirrored[..., 3:4], mirrored[..., 4:]],
                             axis=-1)
    strip_x = tf.concat([image, mirrored], axis=1)
    strip_y = tf.concat([mask, tf.reverse(mask, axis=[1])], axis=1)
    x = tf.roll(strip_x, shift, axis=1)[:, :width]
    y = tf.roll(strip_y, shift, axis=1)[:, :width]
    gamma = tf.exp(tf.cast(log_gamma, x.dtype))
    if extra:
        x = tf.concat([tf.pow(x[..., :3], gamma), x[..., 3:]], axis=-1)
    else:
        x = tf.pow(x, gamma)
    if weights is None:
        return x, y
    strip_w = tf.concat([weights, tf.reverse(weights, axis=[1])], axis=1)
    return x, y, tf.roll(strip_w, shift, axis=1)[:, :width]


def jitter_colour(x, seed):
    """``x`` (H, W, C) float32 in [0, 1] with its RGB's brightness, contrast
    and saturation jittered (stateless, from ``seed`` (2,)); channels past
    RGB are left alone."""
    import tensorflow as tf

    u = tf.random.stateless_uniform((3,), seed, -1.0, 1.0)
    rgb = x[..., :3] + BRIGHTNESS * u[0]
    mean = tf.reduce_mean(rgb, axis=[0, 1, 2], keepdims=True)
    rgb = mean + (rgb - mean) * tf.exp(CONTRAST_LOG * u[1])
    grey = tf.reduce_mean(rgb, axis=-1, keepdims=True)
    rgb = grey + (rgb - grey) * tf.exp(SATURATION_LOG * u[2])
    return tf.concat([tf.clip_by_value(rgb, 0.0, 1.0), x[..., 3:]], axis=-1)


def warp(x, y, weights, seed, rotate: bool = True):
    """``x`` (H, W, C), ``y`` (H, W) and ``weights`` (H, W) or None, zoomed
    and rotated about the Tile's centre (stateless, from ``seed`` (2,)).
    The image is reflected past its edges; the mask is -1 (unlabelled) and
    the weights 0 there. With ``rotate`` False it only zooms (normal maps:
    rotating the picture would turn their x/y components too)."""
    import math

    import tensorflow as tf

    u = tf.random.stateless_uniform((2,), seed, -1.0, 1.0)
    zoom = tf.exp(ZOOM_LOG * u[0])
    angle = (ROTATE * math.pi / 180.0) * u[1] if rotate else tf.constant(0.0)
    h, w = tf.shape(x)[0], tf.shape(x)[1]
    cx, cy = (tf.cast(w, tf.float32) - 1) / 2, (tf.cast(h, tf.float32) - 1) / 2
    # the transform maps each output pixel to where it samples the input
    c, s = tf.cos(angle) / zoom, tf.sin(angle) / zoom
    transform = tf.stack([c, -s, cx - c * cx + s * cy,
                          s, c, cy - s * cx - c * cy, 0.0, 0.0])[None]

    def apply(image, interpolation, fill_mode, fill):
        return tf.raw_ops.ImageProjectiveTransformV3(
            images=image[None], transforms=transform, output_shape=tf.stack([h, w]),
            fill_value=fill, interpolation=interpolation, fill_mode=fill_mode)[0]

    x = apply(x, "BILINEAR", "REFLECT", 0.0)
    y = tf.cast(apply(tf.cast(y, tf.float32)[..., None], "NEAREST", "CONSTANT", -1.0)[..., 0],
                tf.int32)
    if weights is None:
        return x, y
    return x, y, apply(weights[..., None], "NEAREST", "CONSTANT", 0.0)[..., 0]


def make_dataset(ts: TrainingSet, batch_size: int, augment_rolls: int = 0, *,
                 shuffle: bool = True, seed: int | None = None,
                 colour: bool = False, warp_tiles: bool = False):
    """``ts`` as a ``tf.data.Dataset`` of ``(x, y, w)`` batches: x (B, H, W, C)
    float32 in [0, 1], y (B, H, W) int32 (-1 unlabelled, ignored by the loss),
    w (B, 1, 1) float32 per-sample weights, or (B, H, W) per-pixel ones when
    any sample has them (``Sample.pixel_weights`` times its weight).

    The weights carry two singleton axes because Keras multiplies them against
    the per-PIXEL loss map (B, H, W): a flat (B,) vector fails to broadcast for
    any batch size > 1 ("Dimensions must be equal, ... [5], [5,256,384]").

    With ``augment_rolls`` > 0 every Tile gives ``2 * augment_rolls`` windows
    per epoch; otherwise it is passed as is. ``shuffle`` draws a new order
    each epoch. ``colour`` and ``warp_tiles`` add :func:`jitter_colour` and
    :func:`warp` to every training sample (experimental)."""
    import tensorflow as tf

    samples = ts.samples
    if not samples:
        raise ValueError("no samples to train on")
    h, w, c = samples[0].image.shape
    per = windows(augment_rolls)
    per_pixel = any(s.pixel_weights is not None for s in samples)
    ones = np.full((h, w), 255, np.uint8)
    total = len(samples) * per
    rng = np.random.default_rng(seed)

    def generate():
        order = rng.permutation(total) if shuffle else range(total)
        for k in order:
            i, r = divmod(int(k), per)
            s = samples[i]
            draw = rng.integers(0, 2**31 - 1, 2, dtype=np.int64)  # this sample's random seed
            if per_pixel:
                pw = s.pixel_weights if s.pixel_weights is not None else ones
                yield s.image, s.mask, np.float32(s.weight), np.int32(r), draw, pw
            else:
                yield s.image, s.mask, np.float32(s.weight), np.int32(r), draw

    image_dtype = tf.as_dtype(samples[0].image.dtype)
    mask_dtype = tf.as_dtype(samples[0].mask.dtype)
    ds = tf.data.Dataset.from_generator(generate, output_signature=(
        tf.TensorSpec((h, w, c), image_dtype),
        tf.TensorSpec((h, w), mask_dtype),
        tf.TensorSpec((), tf.float32),
        tf.TensorSpec((), tf.int32),
        tf.TensorSpec((2,), tf.int64),
    ) + ((tf.TensorSpec((h, w), tf.uint8),) if per_pixel else ()))

    def to_float(image):
        x = tf.cast(image, tf.float32)
        return x / 255.0 if image_dtype == tf.uint8 else x

    def prepare(image, mask, weight, window, draw, pixel_weights=None):
        x, y = to_float(image), tf.cast(mask, tf.int32)
        pw = None if pixel_weights is None else tf.cast(pixel_weights, tf.float32) / 255.0
        seeds = tf.random.experimental.stateless_split(draw, 3)
        if augment_rolls > 0:
            log_gamma = tf.random.stateless_uniform((), seeds[0], -GAMMA_LOG, GAMMA_LOG)
            if pw is None:
                x, y = augment(x, y, window, augment_rolls, log_gamma)
            else:
                x, y, pw = augment(x, y, window, augment_rolls, log_gamma, pw)
        if warp_tiles:
            if pw is None:
                x, y = warp(x, y, None, seeds[1], rotate=c <= 3)
            else:
                x, y, pw = warp(x, y, pw, seeds[1], rotate=c <= 3)
        if colour:
            x = jitter_colour(x, seeds[2])
        if pw is None:
            return x, y, tf.reshape(weight, (1, 1))
        return x, y, pw * weight

    ds = (ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE, deterministic=not shuffle)
          .batch(batch_size)
          .prefetch(tf.data.AUTOTUNE))
    # from_generator can't know its length; Keras uses it for the epoch's steps.
    return ds.apply(tf.data.experimental.assert_cardinality(
        n_batches(len(samples), augment_rolls, batch_size)))
