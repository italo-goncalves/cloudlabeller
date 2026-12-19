"""U-Nets on pretrained encoders (``ml/encoders.py``), built without their
ImageNet weights (no download): shapes, skips, frozen BatchNorm, the input
scaling, and a step of training through the app's trainer.

TensorFlow tests are opt-in:

    CLOUDLABELLER_TF_TESTS=1 python -m pytest tests/test_encoders.py -q
"""

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("CLOUDLABELLER_TF_TESTS"),
                                reason="TF tests are opt-in: set CLOUDLABELLER_TF_TESTS=1")

NAMES = ["mobilenetv2", "efficientnetb0", "resnet50"]


@pytest.mark.parametrize("name", NAMES)
def test_a_tile_comes_back_as_class_probabilities_at_its_size(name):
    from cloudlabeller.ml.encoders import build_encoder_unet

    model = build_encoder_unet(name, 4, 64, channels=4, weights=None)
    x = np.random.default_rng(0).random((2, 64, 64, 3)).astype(np.float32)
    p = model(x, training=False).numpy()
    assert p.shape == (2, 64, 64, 4)
    np.testing.assert_allclose(p.sum(-1), 1.0, rtol=1e-5)


def test_skips_are_the_usual_layers_at_each_stride():
    import tensorflow as tf

    from cloudlabeller.ml.encoders import skip_layers

    resnet = tf.keras.applications.ResNet50(include_top=False, weights=None,
                                            input_shape=(256, 256, 3))
    assert skip_layers(resnet, 256) == {
        2: "conv1_relu", 4: "conv2_block3_out", 8: "conv3_block4_out",
        16: "conv4_block6_out", 32: "conv5_block3_out"}


def test_batchnorm_stays_frozen_and_the_encoder_freezes_and_thaws():
    import tensorflow as tf

    from cloudlabeller.ml.encoders import build_encoder_unet, set_encoder_trainable

    model = build_encoder_unet("mobilenetv2", 3, 64, channels=4, weights=None)
    encoder = model.get_layer("encoder_features")
    bn = [l for l in encoder.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    convs = [l for l in encoder.layers if isinstance(l, tf.keras.layers.Conv2D)]
    assert bn and not any(l.trainable for l in bn)
    set_encoder_trainable(model, False)
    assert not any(l.trainable for l in convs)
    decoder_weights = len(model.trainable_weights)
    set_encoder_trainable(model, True)
    assert all(l.trainable for l in convs) and not any(l.trainable for l in bn)
    assert len(model.trainable_weights) > decoder_weights


def test_the_input_is_scaled_as_each_backbone_was_trained():
    from cloudlabeller.ml.encoders import _scale

    rgb = np.array([[[[0.5, 0.4, 0.3]]]], np.float32)            # a buff sandstone
    np.testing.assert_allclose(np.asarray(_scale(rgb, "caffe"))[0, 0, 0],
                               [76.5 - 103.939, 102 - 116.779, 127.5 - 123.68], rtol=1e-5)
    np.testing.assert_allclose(np.asarray(_scale(rgb, "tf"))[0, 0, 0], [0.0, -0.2, -0.4],
                               atol=1e-6)
    np.testing.assert_allclose(np.asarray(_scale(rgb, "torch_255"))[0, 0, 0], [127.5, 102, 76.5],
                               rtol=1e-6)


def test_a_size_the_encoder_cant_halve_five_times_is_refused():
    from cloudlabeller.ml.encoders import build_encoder_unet

    with pytest.raises(ValueError, match="divisible by 32"):
        build_encoder_unet("resnet50", 3, 48, weights=None)


def test_it_trains_and_predicts_a_photo_through_the_app():
    from cloudlabeller.ml import inference, trainer
    from cloudlabeller.ml.dataset_builder import Sample, TrainingSet
    from cloudlabeller.ml.encoders import build_encoder_unet, set_encoder_trainable
    from cloudlabeller.ml.losses import make_loss
    from cloudlabeller.ml.model_spec import ModelSpec
    from cloudlabeller.ml.unet import compile_model

    rng = np.random.default_rng(0)
    samples = [Sample(f"t{i}", rng.integers(0, 256, (64, 64, 3)).astype(np.uint8),
                      rng.integers(-1, 3, (64, 64)).astype(np.int16), 1.0) for i in range(4)]
    model = build_encoder_unet("efficientnetb0", 3, 64, channels=4, weights=None)
    for frozen in (True, False):
        set_encoder_trainable(model, not frozen)
        compile_model(model, make_loss("cross_entropy", [1.0, 2.0, 0.5]),
                      learning_rate=1e-4 if frozen else 1e-5)
        _, history, _ = trainer.train(model, TrainingSet(samples), TrainingSet(samples[:2]),
                                      epochs=1, batch_size=2, augment_rolls=1, warp_tiles=True)
        assert np.isfinite(history["loss"][0])
    spec = ModelSpec(tile_size=64, shrink=1, blocks=4)
    photo = rng.integers(0, 256, (100, 150, 3)).astype(np.uint8)
    labels, uncertainty = inference.predict(model, photo, spec, 3, flip=True)
    assert labels.shape == uncertainty.shape == (100, 150)


def _tiles(rng, n=4, size=64):
    from cloudlabeller.ml.dataset_builder import Sample, TrainingSet

    return TrainingSet([Sample(f"t{i}", rng.integers(0, 256, (size, size, 3)).astype(np.uint8),
                               rng.integers(-1, 3, (size, size)).astype(np.int16), 1.0)
                        for i in range(n)])


def test_two_phases_freeze_the_encoder_first_and_keep_the_best_epoch(monkeypatch):
    import tensorflow as tf

    from cloudlabeller.ml import trainer
    from cloudlabeller.ml.encoders import build_encoder_unet
    from cloudlabeller.ml.losses import make_loss

    tiles = _tiles(np.random.default_rng(1))
    model = build_encoder_unet("mobilenetv2", 3, 64, channels=4, weights=None)
    encoder = model.get_layer("encoder_features").layers
    conv = next(l for l in encoder if isinstance(l, tf.keras.layers.Conv2D))
    seen = []
    real = trainer.train

    def spy(m, *a, **k):
        seen.append((conv.trainable, float(m.optimizer.learning_rate.numpy()), k["epochs"]))
        return real(m, *a, **k)

    monkeypatch.setattr(trainer, "train", spy)
    messages = []
    model, history, outcome = trainer.train_pretrained(
        model, make_loss("cross_entropy"), tiles, _tiles(np.random.default_rng(2), 2),
        frozen_epochs=2, epochs=3, batch_size=2, augment_rolls=1,
        progress=lambda f, m="": messages.append(m))
    assert [s[0] for s in seen] == [False, True]
    np.testing.assert_allclose([s[1] for s in seen], [trainer.FROZEN_LR, trainer.FINE_TUNE_LR])
    assert [s[2] for s in seen] == [2, 3]
    assert outcome["frozen_epochs"] == 2 and outcome["epochs_run"] == 5
    assert len(history["val_loss"]) == 5
    assert outcome["best_epoch"] == int(np.argmin(history["val_loss"]))
    assert any(m.startswith("[decoder only] epoch") for m in messages)
    assert any(m.startswith("[fine-tuning] epoch") for m in messages)


def test_a_saved_model_loads_back_without_imagenet_and_predicts_the_same(tmp_path):
    from cloudlabeller.ml import model_store
    from cloudlabeller.ml.model_spec import ModelSpec
    from cloudlabeller.ml.unet import build_model_from_spec

    spec = ModelSpec(tile_size=64, shrink=1, channels=4, encoder="efficientnetb0")
    model = build_model_from_spec(spec, 3, pretrained=False)
    model_store.save_model(model, tmp_path, "m", spec=spec, n_classes=3, input_size=(64, 64))
    loaded, manifest = model_store.load_model(tmp_path, "m")
    assert manifest["spec"]["encoder"] == "efficientnetb0"
    x = np.random.default_rng(3).random((1, 64, 64, 3)).astype(np.float32)
    np.testing.assert_allclose(loaded(x, training=False).numpy(),
                               model(x, training=False).numpy(), atol=1e-6)
