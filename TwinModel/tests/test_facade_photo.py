"""Photo facades of landmarks (``tools/landmarks.py`` ``facade_photo``): a textured quad just outside the wall."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from shapely.geometry import box

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import landmarks  # noqa: E402
from twinmodel.export.ue import MeshBuilder  # noqa: E402
from twinmodel.frame import LocalFrame  # noqa: E402


class _Flat:
    def sample_z(self, x, y):
        return np.zeros_like(np.asarray(x, dtype=float)) + 10.0


def _quad(from_xy, to_xy):
    frame = LocalFrame(38.35, -0.49)
    fp = box(0.0, 0.0, 40.0, 20.0)       # the south wall runs along y = 0
    spec = {"id": "t", "osm_way": 1, "height": 18.0,
            "from": list(frame.to_wgs84(*from_xy)), "to": list(frame.to_wgs84(*to_xy))}
    mb = MeshBuilder()
    assert landmarks.facade_photo(mb, spec, _Flat(), frame, {1: fp})
    return mb.arrays()


def test_quad_sits_outside_the_wall_and_faces_out():
    pos, nrm, uv, faces = _quad((2.0, -1.0), (38.0, 1.0))   # points near the south wall, snapped onto it
    assert np.allclose(pos[:, 1], -landmarks.PHOTO_OFFSET, atol=1e-6), pos
    assert np.allclose(nrm[:, :2], [0.0, -1.0]), nrm      # south, away from the building
    assert abs(pos[:, 2].max() - 28.0) < 1e-6 and abs(pos[:, 2].min() - (10.0 - landmarks.SINK)) < 1e-6
    for f in faces.reshape(-1, 3):                         # the winding agrees with the normal (front face)
        a, b, c = pos[f]
        assert np.dot(np.cross(b - a, c - a), nrm[f[0]]) > 0


def test_reversed_from_to_still_faces_out_and_keeps_u():
    pos, nrm, uv, faces = _quad((38.0, 0.0), (2.0, 0.0))   # building on the right of from->to
    assert np.allclose(nrm[:, :2], [0.0, -1.0])
    for f in faces.reshape(-1, 3):
        a, b, c = pos[f]
        assert np.dot(np.cross(b - a, c - a), nrm[f[0]]) > 0
    east = pos[:, 0] > 20
    assert np.allclose(uv[east, 0], 0.0) and np.allclose(uv[~east, 0], 1.0)   # u = 0 at "from" (east)


def test_u_runs_from_from_to_to_and_v_down_the_image():
    pos, nrm, uv, faces = _quad((2.0, 0.0), (38.0, 0.0))
    left = pos[:, 0] < 20
    assert np.allclose(uv[left, 0], 0.0) and np.allclose(uv[~left, 0], 1.0)
    top = pos[:, 2] > 20
    assert np.allclose(uv[top, 1], 0.0) and np.all(uv[~top, 1] > 1.0)   # v = 0 at the top row of the photo


def test_unknown_building_is_skipped():
    frame = LocalFrame(38.35, -0.49)
    spec = {"id": "t", "osm_way": 2, "height": 18.0, "from": [-0.49, 38.35], "to": [-0.4899, 38.35]}
    assert landmarks.facade_photo(MeshBuilder(), spec, _Flat(), frame, {}) is False
