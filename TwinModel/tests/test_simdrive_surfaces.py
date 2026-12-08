"""SimDrive: parks become lawn, and thin raised necks between carriageway are paved (no network)."""
from __future__ import annotations

from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from twinmodel.model import Building
from twinmodel.surfaces import _cut_thin_necks, build_surfaces
from tests import synthetic


def _road_with_block_behind():
    """The straight road plus a building 60 m away: in a city, streets and buildings surround a
    park, so the fill extent covers it (here the building stretches it past the park)."""
    m = synthetic.straight_road(with_building=False)
    m.buildings.append(Building(id="far", footprint=box(-10, -70, 10, -60), levels=3))
    return m


def _union(model, kind):
    return unary_union([s.geometry for s in model.surfaces if s.kind == kind])


def test_park_is_lawn_also_beyond_the_ground_reach():
    m = _road_with_block_behind()
    # a park beside the road, 8 m past its right sidewalk, 40 m deep (the middle of a park is
    # beyond the street ground fill)
    park = box(-40, -48, 40, -8)
    m.metadata["park_areas_wkt"] = [park.wkt]
    m.metadata["plaza_areas_wkt"] = []
    build_surfaces(m)
    lawn = _union(m, "lawn")
    assert lawn.covers(Point(0, -40)), "the middle of the park has lawn"
    assert lawn.covers(Point(0, -20))
    assert lawn.intersection(_union(m, "drivable")).area < 1e-6
    assert lawn.intersection(_union(m, "sidewalk")).area < 1e-6
    assert m.metadata["surfaces"]["park_lawn_area"] > 0.8 * park.area


def test_square_wins_over_park():
    m = _road_with_block_behind()
    m.metadata["park_areas_wkt"] = [box(-40, -48, 40, -8).wkt]
    m.metadata["plaza_areas_wkt"] = [box(-10, -30, 10, -20).wkt]
    build_surfaces(m)
    assert not _union(m, "lawn").covers(Point(0, -25))
    assert _union(m, "plaza").covers(Point(0, -25))


def test_without_parks_nothing_changes():
    a = build_surfaces(synthetic.straight_road())
    b = synthetic.straight_road()
    b.metadata["park_areas_wkt"] = []
    b = build_surfaces(b)
    assert sorted((s.kind, round(s.geometry.area, 3)) for s in a.surfaces) == \
        sorted((s.kind, round(s.geometry.area, 3)) for s in b.surfaces)


def test_thin_neck_across_the_road_is_cut():
    road = box(0, 0, 40, 8).difference(box(19.95, 0, 20.05, 8))  # hairline gap across the road
    walk = box(0, 8, 40, 11).union(box(19.95, 0, 20.05, 8))      # sidewalk filling the gap
    kept, necks = _cut_thin_necks(walk, road)
    assert len(necks) == 1 and necks[0].bounds[1] < 1 and necks[0].bounds[3] > 7
    assert not kept.intersects(Point(20, 4))
    assert kept.covers(Point(20, 9.5)) and abs(kept.area - 120) < 0.5  # the sidewalk keeps its corners


def test_sidewalk_narrowing_at_a_wall_is_kept():
    road = box(0, 0, 40, 8)
    walk = box(0, 8, 40, 11).union(box(19.9, 11, 20.1, 14))  # a thin nib towards the buildings
    kept, necks = _cut_thin_necks(walk, road)
    assert not necks and kept.equals(walk)
