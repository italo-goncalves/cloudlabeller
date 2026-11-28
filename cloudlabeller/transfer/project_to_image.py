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

"""Cloud labels -> per-image mask by splatting visible points into pixels."""

from __future__ import annotations

import numpy as np

from cloudlabeller.core import sources as src
from cloudlabeller.core.dataset import Camera, PointCloud
from cloudlabeller.core.label_schema import UNLABELLED_ID
from cloudlabeller.transfer import projection as hb


def cloud_to_image(
    cloud: PointCloud,
    cloud_labels: np.ndarray,
    camera: Camera,
    splat_radius: int = 2,
    name: str | None = None,
    visibility=None,          # optional transfer.visibility.VisibilityIndex
) -> np.ndarray:
    """Render the cloud's labels into an (H, W) int32 mask for one image.

    Each visible, labelled point paints its class into the pixel it projects to
    (with a square splat to fill the gaps between sparse points). Pass ``name``
    and a :class:`VisibilityIndex` to reuse the cached camera↔point visibility.
    """
    h, w = int(camera.height), int(camera.width)
    mask = np.full((h, w), UNLABELLED_ID, dtype=np.int32)

    if visibility is not None and name is not None:
        pt_idx, pix = visibility.get(name, cloud, camera)
    else:
        pt_idx, pix = hb.visible_point_pixels(cloud, camera)
    if pt_idx.size == 0:
        return mask
    classes = cloud_labels[pt_idx]
    keep = classes != UNLABELLED_ID
    cols, rows, classes = pix[keep, 0], pix[keep, 1], classes[keep]

    r = max(splat_radius, 0)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            rr = np.clip(rows + dy, 0, h - 1)
            cc = np.clip(cols + dx, 0, w - 1)
            mask[rr, cc] = classes
    return mask


def cloud_layers_to_image(
    cloud: PointCloud,
    cloud_labels: np.ndarray,
    point_source: np.ndarray,
    point_uncertainty: np.ndarray,
    camera: Camera,
    splat_radius: int = 2,
    name: str | None = None,
    visibility=None,
    with_predicted: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`cloud_to_image`, with each pixel's source and Uncertainty.

    Returns ``(mask, source, uncertainty)``, each ``(H, W)``: the labels as
    int32; the pixel source as uint8 (``CLOUD`` where the point's label was
    hand-drawn, ``PREDICTED`` where it came from predictions, ``NONE``
    unlabelled; :func:`cloudlabeller.core.sources.projected`); the points'
    Uncertainty as float16 (NaN unlabelled or unknown). Every array takes the
    same point at each pixel.

    Points whose labels came from predictions are left out unless
    ``with_predicted``: only transferred labels go back to the photos
    (ADR-0006). Each point's index is painted once, over the splat, and the
    three layers are looked up from it (a third of the painting).
    """
    h, w = int(camera.height), int(camera.width)
    mask = np.full((h, w), UNLABELLED_ID, dtype=np.int32)
    source = np.zeros((h, w), np.uint8)
    unc = np.full((h, w), np.nan, np.float16)
    if visibility is not None and name is not None:
        pt_idx, pix = visibility.get(name, cloud, camera)
    else:
        pt_idx, pix = hb.visible_point_pixels(cloud, camera)
    if pt_idx.size == 0:
        return mask, source, unc
    idx, cols, rows = _labelled_visible(pt_idx, pix, cloud_labels, point_source, with_predicted)
    if idx.size == 0:
        return mask, source, unc
    which = np.full(h * w, -1, np.int32)               # the point each pixel shows
    order = np.arange(idx.size, dtype=np.int32)
    r = max(splat_radius, 0)
    for dy in range(-r, r + 1):
        rr = np.clip(rows + dy, 0, h - 1) * w
        for dx in range(-r, r + 1):
            which[rr + np.clip(cols + dx, 0, w - 1)] = order
    hit = np.flatnonzero(which >= 0)
    shown = idx[which[hit]]
    mask.reshape(-1)[hit] = cloud_labels[shown]
    source.reshape(-1)[hit] = src.projected(point_source[shown])
    unc.reshape(-1)[hit] = np.asarray(point_uncertainty[shown], np.float16)
    return mask, source, unc


def _labelled_visible(pt_idx, pix, cloud_labels, point_source, with_predicted: bool):
    """The visible points that project a label: ``(indices, cols, rows)``."""
    keep = cloud_labels[pt_idx] != UNLABELLED_ID
    if not with_predicted:
        keep &= point_source[pt_idx] != src.PREDICTED
    return pt_idx[keep], pix[keep, 0], pix[keep, 1]


class CloudProjector:
    """What projecting a labelled cloud into photos needs, held apart from
    the Project, so a worker thread can use it while the Engine's loop
    thread owns the Project: the cloud, its labels with their sources and
    Uncertainty, the photos' cameras and the visibility cache. Built by
    ``Survey.cloud_projector`` on the loop thread (with copies of the label
    arrays when they leave it)."""

    def __init__(self, cloud, labels, source, uncertainty, cameras: dict, visibility,
                 dense: bool) -> None:
        self.cloud, self.labels, self.source, self.uncertainty = cloud, labels, source, uncertainty
        self.cameras, self.visibility, self.dense = cameras, visibility, dense

    def layers(self, name: str):
        """``name``'s projected ``(mask, source, uncertainty)``, or None
        (no camera): :func:`cloud_layers_to_image`, transferred labels only."""
        camera = self.cameras.get(name)
        if camera is None:
            return None
        return cloud_layers_to_image(self.cloud, self.labels, self.source, self.uncertainty,
                                     camera, name=name, visibility=self.visibility)

    def summary(self, name: str) -> tuple[int, float | None]:
        """How many visible points give ``name`` a transferred label, and their
        mean Uncertainty (None: none known), without painting the photo:
        what Cloud → Images needs to mark a photo."""
        camera = self.cameras.get(name)
        if camera is None:
            return 0, None
        pt_idx, pix = self.visibility.get(name, self.cloud, camera)
        idx = _labelled_visible(pt_idx, pix, self.labels, self.source, False)[0]
        u = np.asarray(self.uncertainty[idx], np.float32)
        known = np.isfinite(u)
        return int(idx.size), float(u[known].mean()) if known.any() else None
