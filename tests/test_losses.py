"""The U-Net's losses (``ml/losses.py``): each against a NumPy reference,
unlabelled pixels ignored, the label sources' weights respected.

The Class-weight helpers run always; the TensorFlow ones are opt-in, like
the training smoke test:

    CLOUDLABELLER_TF_TESTS=1 python -m pytest tests/test_losses.py -q
"""

import os

import numpy as np
import pytest

from cloudlabeller.ml.losses import FOCAL_GAMMA, class_weights, label_counts

needs_tf = pytest.mark.skipif(not os.environ.get("CLOUDLABELLER_TF_TESTS"),
                              reason="TF tests are opt-in: set CLOUDLABELLER_TF_TESTS=1")


# -- Class weights -----------------------------------------------------------------
def test_class_weights_are_inverse_frequency_averaging_one_per_pixel():
    counts = np.array([600, 300, 100])
    w = class_weights(counts)
    assert w == pytest.approx([1000 / 1800, 1000 / 900, 1000 / 300])
    assert float((w * counts).sum() / counts.sum()) == pytest.approx(1.0)


def test_class_weights_cap_rare_classes_and_leave_absent_ones_at_one():
    w = class_weights([100000, 10, 0], max_weight=10)
    assert w[1] == pytest.approx(10.0)
    assert w[2] == 1.0
    assert class_weights([0, 0]).tolist() == [1.0, 1.0]


def test_label_counts_skip_unlabelled_pixels():
    masks = [np.array([[-1, 0], [2, 2]]), np.array([[1, -1], [-1, -1]])]
    assert label_counts(masks, 4).tolist() == [1, 1, 2, 0]


# -- the losses, against NumPy ----------------------------------------------------
def _batch(seed=0, b=2, h=6, w=5, k=4):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(b, h, w, k))
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    y = rng.integers(-1, k, size=(b, h, w))
    return y.astype(np.int32), p.astype(np.float32)


def _reference(name, y, p, weight=None, cw=None):
    lab = y != -1
    w = lab.astype(np.float64) if weight is None else lab * np.broadcast_to(weight, y.shape)
    ys = np.where(lab, y, 0)
    pt = np.take_along_axis(p, ys[..., None], -1)[..., 0].astype(np.float64)
    total = 0.0
    if name != "dice":
        term = -np.log(pt)
        if name == "focal":
            term = term * (1 - pt) ** FOCAL_GAMMA
        wt = w if cw is None else w * np.asarray(cw)[ys]
        total += (wt * term).sum() / wt.sum()
    if name in ("dice", "cross_entropy_dice"):
        scores = []
        for c in range(p.shape[-1]):
            t = (ys == c) & lab
            if not (w * t).sum():
                continue
            inter = (w * t * p[..., c]).sum()
            scores.append(1 - (2 * inter + 1) / ((w * t).sum() + (w * p[..., c]).sum() + 1))
        total += np.mean(scores)
    return total


def _loss(name, y, p, weight=None, cw=None):
    from cloudlabeller.ml.losses import make_loss

    fn = make_loss(name, cw)
    return float(fn(y, p, weight))


@needs_tf
@pytest.mark.parametrize("name", ["cross_entropy", "focal", "dice", "cross_entropy_dice"])
def test_each_loss_matches_its_numpy_reference(name):
    y, p = _batch()
    assert _loss(name, y, p) == pytest.approx(_reference(name, y, p), rel=1e-4)
    tile_w = np.array([1.0, 0.25], np.float32).reshape(2, 1, 1)
    assert _loss(name, y, p, tile_w) == pytest.approx(_reference(name, y, p, tile_w), rel=1e-4)
    pixel_w = np.random.default_rng(1).random(y.shape).astype(np.float32)
    assert _loss(name, y, p, pixel_w) == pytest.approx(_reference(name, y, p, pixel_w), rel=1e-4)


@needs_tf
def test_plain_cross_entropy_is_keras_own_with_unlabelled_ignored():
    import tensorflow as tf

    y, p = _batch(seed=2)
    keras = tf.keras.losses.SparseCategoricalCrossentropy(ignore_class=-1)
    assert _loss("cross_entropy", y, p) == pytest.approx(float(keras(y, p)), rel=1e-4)


@needs_tf
@pytest.mark.parametrize("name", ["cross_entropy", "focal", "dice", "cross_entropy_dice"])
def test_what_the_network_says_at_unlabelled_pixels_changes_nothing(name):
    y, p = _batch(seed=3)
    other = _batch(seed=4)[1]
    lab = (y != -1)[..., None]
    mixed = np.where(lab, p, other)
    assert _loss(name, y, mixed) == pytest.approx(_loss(name, y, p), rel=1e-5)
    # a pixel weighted 0 (a predicted label) is as good as unlabelled
    zero = np.where(y == 1, 0.0, 1.0).astype(np.float32)
    assert _loss(name, y, p, zero) == pytest.approx(_loss(name, np.where(y == 1, -1, y), p),
                                                  rel=1e-5)


@needs_tf
def test_class_weights_reweight_the_cross_entropy_but_not_dice():
    y, p = _batch(seed=5)
    cw = np.array([0.5, 1.0, 3.0, 1.5], np.float32)
    assert _loss("cross_entropy", y, p, cw=cw) == pytest.approx(
        _reference("cross_entropy", y, p, cw=cw), rel=1e-4)
    assert _loss("focal", y, p, cw=cw) == pytest.approx(_reference("focal", y, p, cw=cw), rel=1e-4)
    assert _loss("dice", y, p, cw=cw) == pytest.approx(_loss("dice", y, p), rel=1e-6)


@needs_tf
def test_a_perfect_prediction_scores_near_zero_and_an_unlabelled_batch_zero():
    y, _ = _batch(seed=6)
    ys = np.where(y == -1, 0, y)
    perfect = np.eye(4, dtype=np.float32)[ys]
    for name in ("cross_entropy", "focal", "dice", "cross_entropy_dice"):
        assert _loss(name, y, perfect) < 1e-3
        assert _loss(name, np.full_like(y, -1), perfect) == 0.0


@needs_tf
def test_dice_counts_a_rare_class_as_much_as_a_common_one():
    """Getting a rare Class all wrong costs Dice as much as getting a common
    one all wrong; cross-entropy barely notices the rare one."""
    y = np.zeros((1, 10, 10), np.int32)
    y[0, 0, :2] = 1                                     # 2 of 100 pixels
    right = np.eye(2, dtype=np.float32)[y]
    miss_rare = right.copy()
    miss_rare[y == 1] = [0.9, 0.1]
    dice = _loss("dice", y, miss_rare)
    ce = _loss("cross_entropy", y, miss_rare)
    assert dice > 0.25          # the rare Class' Dice loss is ~0.56, half of the mean
    assert ce < 0.06            # two pixels of 100 at -log 0.1


@needs_tf
def test_unknown_loss_is_refused():
    from cloudlabeller.ml.losses import make_loss

    with pytest.raises(ValueError, match="unknown loss"):
        make_loss("hinge")


# -- the spec and the model ---------------------------------------------------------
def test_the_spec_names_a_known_loss_and_old_models_keep_plain_cross_entropy():
    """New models balance the Classes; a model saved before the option
    existed trained without, and resuming it mustn't change its loss."""
    from cloudlabeller.ml.model_spec import ModelSpec

    assert "loss must be one of" in ModelSpec(loss="hinge").validate()
    assert ModelSpec().balance_classes is True
    old_model = ModelSpec.from_manifest({"tile_size": 512, "shrink": 2})
    assert (old_model.loss, old_model.balance_classes) == ("cross_entropy", False)
    new_model = ModelSpec.from_manifest(ModelSpec(balance_classes=True).to_dict())
    assert new_model.balance_classes is True
    # Model settings saved by 0.4.0 never chose: they take the new default
    assert ModelSpec.from_dict({"tile_size": 512, "shrink": 2}).balance_classes is True
    assert ModelSpec(loss="cross_entropy_dice", balance_classes=True).validate() is None


@needs_tf
@pytest.mark.parametrize("loss", ["cross_entropy", "focal", "dice", "cross_entropy_dice"])
def test_a_model_trains_with_each_loss_and_per_pixel_weights(loss):
    from cloudlabeller.ml import trainer
    from cloudlabeller.ml.dataset_builder import Sample, TrainingSet
    from cloudlabeller.ml.model_spec import ModelSpec
    from cloudlabeller.ml.unet import build_model_from_spec

    rng = np.random.default_rng(0)
    samples = []
    for i in range(4):
        mask = rng.integers(-1, 3, (32, 32)).astype(np.int16)
        weights = rng.integers(0, 256, (32, 32)).astype(np.uint8)
        samples.append(Sample(f"t{i}", rng.integers(0, 256, (32, 32, 3)).astype(np.uint8),
                              mask, 1.0, pixel_weights=weights))
    spec = ModelSpec(tile_size=32, shrink=1, channels=4, blocks=2, loss=loss,
                     balance_classes=True, encoder="unet")
    model = build_model_from_spec(spec, 3, class_weights=np.array([0.5, 1.0, 2.0]))
    _, history, _ = trainer.train(model, TrainingSet(samples), TrainingSet(samples[:2]),
                                  epochs=1, batch_size=2, augment_rolls=1)
    assert np.isfinite(history["loss"][0]) and np.isfinite(history["val_loss"][0])
