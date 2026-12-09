"""``streetspace.face_distances`` (vectorised, SimDrive 12/2026) against a plain per-ray reference.

Random rectangular footprints along a curved street, with and without blockers: every sample must
get the same distance (or nan) as casting each ray against the union of the buildings.
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, MultiPolygon, box
from shapely.ops import unary_union

from twinmodel import profiles, streetspace


def _reference(line, buildings, side, step, max_dist, blockers=None):
    S = profiles.get().streetspace
    s, pts, tang = streetspace._samples(line, step)
    out = np.full(len(s), np.nan)
    sign = 1.0 if side == "left" else -1.0
    for i, (p, (tx, ty)) in enumerate(zip(pts, tang)):
        nx, ny = -ty * sign, tx * sign
        ray = LineString([(p.x, p.y), (p.x + nx * max_dist, p.y + ny * max_dist)])
        hit = ray.intersection(buildings)
        if hit.is_empty:
            continue
        d = p.distance(hit)
        if blockers is not None:
            bh = ray.intersection(blockers)
            if not bh.is_empty:
                db = min((p.distance(g) for g in getattr(bh, "geoms", [bh]) if p.distance(g) >= S.blocker_min_dist_m),
                         default=math.inf)
                if db < d:
                    continue
        out[i] = d
    return s, out


def _scene(seed):
    rng = np.random.default_rng(seed)
    xs = np.linspace(0, 200, 60)
    line = LineString(np.column_stack([xs, 8 * np.sin(xs / 30.0)]))
    boxes = []
    for _ in range(120):          # > 64 parts so local_buildings uses its STRtree path
        x, y = rng.uniform(-10, 210), rng.uniform(-40, 40)
        if abs(y - 8 * math.sin(x / 30.0)) < 6:
            continue
        w, h = rng.uniform(3, 15), rng.uniform(3, 15)
        boxes.append(box(x, y, x + w, y + h))
    return line, unary_union(boxes)


def test_matches_reference_without_blockers():
    with profiles.use("eu_dense"):
        for seed in range(3):
            line, b = _scene(seed)
            for side in ("left", "right"):
                s1, d1 = streetspace.face_distances(line, b, side, step=2.0, max_dist=30.0)
                s2, d2 = _reference(line, b, side, 2.0, 30.0)
                assert np.allclose(s1, s2)
                assert np.array_equal(np.isnan(d1), np.isnan(d2))
                assert np.allclose(d1[~np.isnan(d1)], d2[~np.isnan(d2)], atol=1e-9)


def test_matches_reference_with_blockers():
    with profiles.use("eu_dense"):
        line, b = _scene(7)
        blockers = LineString([(0, 12), (200, 12)]).union(LineString([(0, -10), (200, -10)]))
        for side in ("left", "right"):
            s1, d1 = streetspace.face_distances(line, b, side, step=2.0, max_dist=30.0, blockers=blockers)
            s2, d2 = _reference(line, b, side, 2.0, 30.0, blockers)
            assert np.array_equal(np.isnan(d1), np.isnan(d2))
            assert np.allclose(d1[~np.isnan(d1)], d2[~np.isnan(d2)], atol=1e-9)
