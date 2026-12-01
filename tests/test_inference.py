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

"""Predict-all: photos prepared ahead of the GPU, results written behind it.
The network is faked, so these run without TensorFlow."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from cloudlabeller.ml import inference


@pytest.fixture
def fake_predict(monkeypatch):
    calls = []

    def predict(model, image, spec, n_classes, size=None, flip=False):
        calls.append(int(image[0, 0, 0]))
        time.sleep(0.02)                             # the GPU's turn
        return np.full((2, 3), image[0, 0, 0], np.int32), np.full((2, 3), 0.25, np.float16)
    monkeypatch.setattr(inference, "predict", predict)
    return calls


def test_every_photo_is_predicted_in_order_with_loads_ahead(tmp_path, fake_predict):
    names = [f"p{k}.jpg" for k in range(7)]
    loaded_on = {}
    in_flight = []
    lock = threading.Lock()

    def loader(name):
        k = int(name[1:-4])
        loaded_on[name] = threading.current_thread().name
        with lock:
            in_flight.append(k)
        time.sleep(0.03)                             # decoding, the normal map
        if k == 3:
            return None                              # no normals for it
        return np.full((4, 4, 3), k, np.uint8)

    seen = []
    out = inference.predict_all(object(), names, loader, tmp_path, spec=None, n_classes=2,
                                model_name="m", progress=lambda f, m: seen.append(m))
    assert fake_predict == [0, 1, 2, 4, 5, 6]                     # in order, 3 skipped
    assert sorted(out) == [n for n in names if n != "p3.jpg"]
    assert all(v == pytest.approx(0.25) for v in out.values())
    assert loaded_on["p0.jpg"] == threading.main_thread().name    # the first alone
    assert all(loaded_on[n].startswith("load") for n in names[1:])
    assert any("Skipped p3.jpg" in m for m in seen) and seen[-1].endswith("(7/7)")
    for n in out:                                                  # written behind
        with np.load(tmp_path / f"{n}.npz") as d:
            assert d["labels"].dtype == np.int16 and str(d["model"]) == "m"
            assert int(d["labels"][0, 0]) == int(n[1:-4])


def test_a_new_prediction_replaces_a_0_3_0_one(tmp_path, fake_predict):
    old = tmp_path / "p1.jpg.npy"
    old.write_bytes(b"")
    inference.predict_all(object(), ["p1.jpg"], lambda n: np.ones((4, 4, 3), np.uint8),
                          tmp_path, spec=None, n_classes=2)
    assert not old.exists() and (tmp_path / "p1.jpg.npz").exists()


def test_a_failed_load_fails_the_run(tmp_path, fake_predict):
    def loader(name):
        if name == "p2.jpg":
            raise OSError("unreadable")
        return np.zeros((4, 4, 3), np.uint8)

    with pytest.raises(OSError):
        inference.predict_all(object(), ["p0.jpg", "p1.jpg", "p2.jpg"], loader, tmp_path,
                              spec=None, n_classes=2)


def test_visibility_reads_photos_in_parallel(tmp_path, monkeypatch):
    """The lock guards the RAM cache only: two photos' disk reads overlap."""
    from cloudlabeller.transfer import visibility as vis_mod

    index = vis_mod.VisibilityIndex(tmp_path)
    active, peak = [0], [0]
    lock = threading.Lock()

    def slow_load(path, cfp, xfp):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return np.arange(3), np.zeros((3, 2), np.int32)
    monkeypatch.setattr(index, "_load", slow_load)
    monkeypatch.setattr(vis_mod, "cloud_fingerprint", lambda c: "c" * 16)
    monkeypatch.setattr(vis_mod, "camera_fingerprint", lambda c: "x" * 16)
    threads = [threading.Thread(target=index.get, args=(f"p{k}", None, None)) for k in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] >= 2
    assert index.get("p0", None, None)[0].tolist() == [0, 1, 2]    # cached in RAM


# -- inputs at the network's size -------------------------------------------------------
def _survey_with_normals(tmp_path, h=37, w=53):
    from types import SimpleNamespace

    from cloudlabeller.core.dataset import Camera, PointCloud

    rng = np.random.default_rng(2)
    full = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    camera = Camera(K=np.array([[50.0, 0, w / 2], [0, 50.0, h / 2], [0, 0, 1]]), R=np.eye(3),
                    t=np.zeros(3), width=w, height=h)
    cloud = PointCloud(xyz=rng.random((50, 3)).astype(np.float32),
                       normals=rng.random((50, 3)).astype(np.float32))
    made = []

    def normal_map(name, frame):
        made.append(name)
        return full
    record = SimpleNamespace(camera=camera)
    survey = SimpleNamespace(dataset=SimpleNamespace(image_by_name=lambda n: record,
                                                     dense_cloud=cloud),
                             cache_dir=tmp_path / "cache", normal_map=normal_map)
    return survey, full, made


def test_normal_maps_at_the_network_size_are_made_once_and_kept(tmp_path):
    from cloudlabeller.core.survey import Survey
    from cloudlabeller.ml.tiles import shrink_photo

    survey, full, made = _survey_with_normals(tmp_path)
    small = Survey.small_normal_map(survey, "a.jpg", 8)
    assert np.array_equal(small, shrink_photo(full, 8)) and small.shape == (5, 7, 3)
    again = Survey.small_normal_map(survey, "a.jpg", 8)
    assert np.array_equal(again, small) and made == ["a.jpg"]       # read, not made again
    Survey.small_normal_map(survey, "a.jpg", 4)                      # another shrink: made
    assert made == ["a.jpg", "a.jpg"]
    assert len(list((tmp_path / "cache" / "normals").glob("a.jpg.*.npy"))) == 1   # the newest


def test_the_small_input_equals_the_shrunk_full_input(tmp_path):
    from PIL import Image

    from cloudlabeller.core.survey import Survey
    from cloudlabeller.ml.inputs import load_input, load_small_input
    from cloudlabeller.ml.tiles import shrink_photo

    survey, full, _ = _survey_with_normals(tmp_path)
    survey.small_normal_map = lambda name, shrink: Survey.small_normal_map(survey, name, shrink)
    path = tmp_path / "a.png"
    rgb = np.random.default_rng(3).integers(0, 256, (37, 53, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(path)
    small, size = load_small_input(survey, "a.jpg", path, True, 8)
    assert size == (37, 53)
    assert np.array_equal(small, shrink_photo(load_input(survey, "a.jpg", path, True), 8))
    rgb_only, _ = load_small_input(survey, "a.jpg", path, False, 8)
    assert rgb_only.shape == (5, 7, 3)


def test_predicting_from_the_small_input_gives_the_same_result():
    from cloudlabeller.ml.tiles import predict_photo, predict_small, shrink_photo

    image = np.random.default_rng(5).integers(0, 256, (150, 230, 6), dtype=np.uint8)

    def model(x):                                   # depends on every channel, every pixel
        v = x.mean(axis=-1, keepdims=True)
        return np.concatenate([v, 1 - v], axis=-1)
    full = predict_photo(model, image, 64, 0.35, 8, 2)
    small = predict_small(model, shrink_photo(image, 8), 150, 230, 64, 0.35, 8, 2)
    assert np.array_equal(full[0], small[0]) and np.array_equal(full[1], small[1])

