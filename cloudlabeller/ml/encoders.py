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

"""U-Nets on a pretrained encoder (experimental).

An ImageNet classifier without its head (``tf.keras.applications``) is the
encoder; the decoder is ``unet.decoder_block``, the user's own, called as is.
Its skips are the backbone's last layers at strides 2, 4, 8, 16 and 32,
each squeezed by a 1 × 1 convolution to the decoder block's channels (the
block adds its skip, so the channels must match). The backbone has no
full-resolution layer, so ``unet.encoder_block`` on the input supplies that
skip: thin beds need it.

The model takes what the rest of the app feeds a U-Net, (B, n, n, 3) float32
RGB in [0, 1], and scales it inside to what the backbone was trained on; it
returns (B, n, n, K) softmax, so losses, Tile blending and Uncertainty are
unchanged. ``n`` must divide by 32.

The backbone's BatchNorm layers stay in inference mode: with batches of a
few Tiles their statistics would be noise. :func:`set_encoder_trainable`
freezes or thaws the rest of the backbone, for training in two phases (the
decoder first, then everything at a lower learning rate).

TensorFlow is imported inside the functions, so the module imports without it.
"""

from __future__ import annotations

#: name -> (tf.keras.applications constructor, input scaling)
#: "caffe": BGR in 0..255 minus the ImageNet mean; "tf": -1..1; "torch_255":
#: 0..255 (the model normalises itself, as Keras' EfficientNets do).
BACKBONES = {
    "mobilenetv2": ("MobileNetV2", "tf"),
    "efficientnetb0": ("EfficientNetB0", "torch_255"),
    "resnet50": ("ResNet50", "caffe"),
}

#: The strides the decoder takes a skip from, finest first.
STRIDES = (2, 4, 8, 16, 32)

IMAGENET_BGR_MEAN = (103.939, 116.779, 123.68)


def skip_layers(backbone, size: int) -> dict[int, str]:
    """Each stride's skip: the backbone's last layer whose output is
    ``size / stride`` pixels square. {stride: layer name}."""
    last = {}
    for layer in backbone.layers:
        shape = layer.output.shape
        if len(shape) == 4 and shape[1] == shape[2] and shape[1] and size % shape[1] == 0:
            last[size // shape[1]] = layer.name
    missing = [s for s in STRIDES if s not in last]
    if missing:
        raise ValueError(f"{backbone.name} has no layer at strides {missing} for {size} px")
    return {s: last[s] for s in STRIDES}


def _scale(x, how: str):
    """[0, 1] RGB to the backbone's input."""
    import tensorflow as tf

    if how == "tf":
        return x * 2.0 - 1.0
    if how == "torch_255":
        return x * 255.0
    bgr = x[..., ::-1] * 255.0
    return bgr - tf.constant(IMAGENET_BGR_MEAN, tf.float32)


def build_encoder_unet(name: str, n_classes: int, size: int, *, channels: int = 16,
                       dropout: float = 0.1, filter_size: int = 5,
                       weights: str | None = "imagenet"):
    """A U-Net on the pretrained encoder ``name`` (one of :data:`BACKBONES`)
    for (size, size, 3) Tiles, uncompiled. The decoder's blocks have
    ``channels * 2**k`` channels, as ``u_net``'s do. ``weights`` "imagenet"
    downloads the backbone's weights once (to ``~/.keras/models``); None
    leaves them random (a saved model's weights are loaded over them)."""
    import tensorflow as tf

    from cloudlabeller.ml.unet import decoder_block, encoder_block

    if name not in BACKBONES:
        raise ValueError(f"unknown encoder {name!r}; expected one of {', '.join(BACKBONES)}")
    if size % 32:
        raise ValueError(f"a pretrained encoder needs a size divisible by 32, not {size}")
    constructor, scaling = BACKBONES[name]
    backbone = getattr(tf.keras.applications, constructor)(
        include_top=False, weights=weights, input_shape=(size, size, 3))
    backbone._name = "encoder"
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    skips = skip_layers(backbone, size)
    features = tf.keras.Model(backbone.input,
                              [backbone.get_layer(skips[s]).output for s in STRIDES],
                              name="encoder_features")

    rgb = tf.keras.Input((size, size, 3), name="tile")
    scaled = tf.keras.layers.Lambda(lambda x: _scale(x, scaling), name="imagenet_scaling")(rgb)
    found = features(scaled)
    full = encoder_block(rgb, channels, filter_size=filter_size, dropout_prob=dropout,
                         max_pooling=False)
    out = found[-1]                                     # stride 32
    for k in range(len(STRIDES) - 1, -1, -1):           # strides 16, 8, 4, 2, then 1
        ch = channels * 2 ** k
        skip = found[k - 1] if k > 0 else full
        squeezed = tf.keras.layers.Conv2D(ch, 1, kernel_initializer="HeNormal")(skip)
        out = decoder_block(out, ch, skip_layer=squeezed, filter_size=filter_size,
                            dropout_prob=dropout)
    probs = tf.keras.layers.Conv2D(n_classes, 1, activation="softmax",
                                   kernel_initializer="HeNormal")(out)
    return tf.keras.Model(rgb, probs, name=f"unet_{name}")


def set_encoder_trainable(model, trainable: bool) -> None:
    """Freeze or thaw the pretrained encoder's weights; its BatchNorm layers
    stay frozen either way. Recompile afterwards."""
    import tensorflow as tf

    encoder = model.get_layer("encoder_features")
    encoder.trainable = trainable
    for layer in encoder.layers:
        layer.trainable = trainable and not isinstance(layer, tf.keras.layers.BatchNormalization)
