"""Test-time flips (``inference.with_flips``): the mirrored Tiles' prediction
is mirrored back and averaged in. No TensorFlow needed."""

import numpy as np

from cloudlabeller.ml.inference import with_flips


def test_a_mirror_symmetric_model_is_unchanged():
    def per_pixel(x):                                   # looks at each pixel alone
        p = np.stack([x[..., 0], 1 - x[..., 0]], -1)
        return p
    x = np.random.default_rng(0).random((2, 4, 6, 3)).astype(np.float32)
    np.testing.assert_allclose(with_flips(per_pixel)(x), per_pixel(x), rtol=1e-6)


def test_a_position_biased_model_is_evened_out_and_normals_turn_around():
    seen = []

    def leftish(x):                                     # "Class 0" more on the left
        seen.append(x)
        cols = np.linspace(1, 0, x.shape[2])
        p0 = np.broadcast_to(cols[None, None, :], x.shape[:3])
        return np.stack([p0, 1 - p0], -1)
    x = np.random.default_rng(1).random((1, 3, 5, 6)).astype(np.float32)
    out = with_flips(leftish)(x)
    np.testing.assert_allclose(out, 0.5)                # left and right bias cancel
    mirrored = next(s for s in seen if s is not x)
    np.testing.assert_allclose(mirrored[..., :3], x[:, :, ::-1, :3])
    np.testing.assert_allclose(mirrored[..., 3], 1 - x[:, :, ::-1, 3])
    np.testing.assert_allclose(mirrored[..., 4:], x[:, :, ::-1, 4:])
