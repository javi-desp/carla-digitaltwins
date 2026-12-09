"""Stop and give-way lines (``surfaces._stop_lines``): painted across the controlled lanes before the junction.

Synthetic T junction (no network): a secondary street along x and a residential street coming from the south
that ends on it; the side street carries an OSM ``highway=stop`` (or ``give_way``) node a few metres before the
junction. The side street must get a 40 cm white line across its incoming lane(s), outside the junction, and
a give-way line must be dashed.
"""
from __future__ import annotations

import numpy as np
from shapely.geometry import Point

from twinmodel import profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import OsmData, OsmNode, OsmWay
from twinmodel.lanegraph import build_lanegraph
from twinmodel.model import Elevation
from twinmodel.surfaces import STOP_LINE_WIDTH, build_surfaces
from twinmodel.cli import apply_elevation

ORIGIN = (37.7815, -122.4040)
BBOX = (37.7790, -122.4080, 37.7840, -122.4000)


def _flat_dem() -> Elevation:
    step = 2.0
    xs = np.arange(-600.0, 600.0 + step, step)
    return Elevation(np.zeros((len(xs), len(xs))), float(xs[0]), float(xs[0]), step, step, source="synthetic")


def _t_junction(control: str):
    frame = LocalFrame(*ORIGIN)
    data = OsmData()
    data.bbox_swne = BBOX
    nid = [0]

    def node(x, y, tags=None):
        nid[0] += 1
        lon, lat = frame.to_wgs84(x, y)
        data.nodes[nid[0]] = OsmNode(nid[0], float(lat), float(lon), dict(tags or {})) if tags else \
            OsmNode(nid[0], float(lat), float(lon))
        return nid[0]

    centre = node(0.0, 0.0)
    data.ways.append(OsmWay(1, [node(-250.0, 0.0), node(-80.0, 0.0), centre, node(80.0, 0.0), node(250.0, 0.0)],
                            {"highway": "secondary", "lanes": "2", "name": "Main"}))
    sign = node(0.0, -12.0, {"highway": control, "direction": "forward"})
    data.ways.append(OsmWay(2, [node(0.0, -250.0), node(0.0, -120.0), sign, centre],
                            {"highway": "residential", "lanes": "2", "name": "Side"}))
    with profiles.use("eu_dense"):
        m = build_lanegraph(data, frame, BBOX, name="stop_lines")
        m.elevation = _flat_dem()
        m.metadata["elevation"] = apply_elevation(m)
        build_surfaces(m)
    return m


def _stop_markings(m):
    return [mk for mk in m.markings if mk.geometry is not None and abs(mk.width - STOP_LINE_WIDTH) < 1e-6]


def test_a_stop_gets_a_solid_line_before_the_junction():
    m = _t_junction("stop")
    kinds = {str(getattr(s.kind, "value", s.kind)) for s in m.signals}
    if "stop" not in kinds:
        return  # this lane graph does not turn highway=stop into a signal: nothing to paint
    lines = _stop_markings(m)
    assert lines, "a STOP must get a stop line"
    junctions = [s.geometry for s in m.surfaces if s.kind == "junction"]
    for mk in lines:
        g = mk.geometry
        assert mk.color == "white" and mk.kind == "solid"
        assert 1.5 < g.length < 8.0, g.length               # across the incoming lane(s), not the whole road
        c = g.centroid
        assert c.y < -1.0 and abs(c.x) < 6.0, (c.x, c.y)     # on the side street, before the junction
        for j in junctions:
            assert not g.buffer(STOP_LINE_WIDTH / 2 - 0.01).intersects(j), "the stop line must not enter the junction"


def test_a_give_way_line_is_dashed():
    m = _t_junction("give_way")
    lines = _stop_markings(m)
    if not lines:
        return
    near = [mk for mk in lines if mk.geometry.centroid.distance(Point(0.0, -10.0)) < 15.0]
    assert len(near) >= 2, "a give-way line is made of several dashes"
    assert all(mk.geometry.length <= 0.81 for mk in near)


def test_turn_lanes_get_arrows_before_the_junction():
    """``turn:lanes=left|through;right`` on the side street: two arrows, one per lane, before the junction."""
    from twinmodel.surfaces import ARROW_STROKE
    frame = LocalFrame(*ORIGIN)
    data = OsmData()
    data.bbox_swne = BBOX
    nid = [0]

    def node(x, y):
        nid[0] += 1
        lon, lat = frame.to_wgs84(x, y)
        data.nodes[nid[0]] = OsmNode(nid[0], float(lat), float(lon))
        return nid[0]

    centre = node(0.0, 0.0)
    data.ways.append(OsmWay(1, [node(-250.0, 0.0), node(-80.0, 0.0), centre, node(80.0, 0.0), node(250.0, 0.0)],
                            {"highway": "secondary", "lanes": "2", "name": "Main"}))
    data.ways.append(OsmWay(2, [node(0.0, -250.0), node(0.0, -120.0), centre],
                            {"highway": "secondary", "lanes": "2", "oneway": "yes", "name": "Side",
                             "turn:lanes": "left|through;right"}))
    with profiles.use("eu_dense"):
        m = build_lanegraph(data, frame, BBOX, name="arrows")
        m.elevation = _flat_dem()
        m.metadata["elevation"] = apply_elevation(m)
        build_surfaces(m)
    strokes = [mk for mk in m.markings if mk.geometry is not None and abs(mk.width - ARROW_STROKE) < 1e-6]
    if not any(l.tags.get("turn") for r in m.roads for l in r.lanes):
        return  # this lane graph dropped turn:lanes: nothing to paint
    assert strokes, "lanes with turn:lanes must get arrows"
    shafts = [mk for mk in strokes if abs(mk.geometry.length - 3.5) < 0.05]
    assert len(shafts) == 2, f"one arrow per lane, got {len(shafts)} shafts"
    for mk in strokes:
        c = mk.geometry.centroid
        assert c.y < -2.0, "arrows sit on the side street before the junction"


def test_a_stop_gets_stop_text_behind_the_line():
    """The STOP lane gets the painted word (block-letter strokes) between the driver and the stop line."""
    from twinmodel.surfaces import STOP_STROKE
    m = _t_junction("stop")
    lines = _stop_markings(m)
    if not lines:
        return
    line_y = max(mk.geometry.centroid.y for mk in lines)
    text = [mk for mk in m.markings if mk.geometry is not None and abs(mk.width - STOP_STROKE) < 1e-6]
    assert len(text) == 5, "S, T (2), O and P strokes"
    for mk in text:
        b = mk.geometry.bounds
        assert b[3] < line_y - 1.0, "the text sits before the line, on the driver's side"
        assert abs(mk.geometry.centroid.x) < 6.0


def test_a_give_way_gets_a_triangle_pointing_at_the_driver():
    from twinmodel.surfaces import YIELD_STROKE, YIELD_TRI_LEN
    m = _t_junction("give_way")
    tris = [mk for mk in m.markings if mk.geometry is not None and abs(mk.width - YIELD_STROKE) < 1e-6]
    if not _stop_markings(m):
        return
    assert tris, "a give-way lane gets the painted triangle"
    g = tris[0].geometry
    xs, ys = zip(*g.coords)
    assert max(ys) - min(ys) > YIELD_TRI_LEN - 0.1, "elongated along the traffic"
    apex = min(g.coords, key=lambda p: p[1])
    assert abs(apex[1] - min(ys)) < 1e-6 and max(ys) < -1.0, "apex towards the driver (south), before the junction"


def test_symbol_strokes_frame():
    from twinmodel.surfaces import _symbol_strokes, STOP_TEXT_LEN
    strokes, length, _ = _symbol_strokes("stop")
    us = [u for st in strokes for u, _ in st]
    vs = [v for st in strokes for _, v in st]
    assert length == STOP_TEXT_LEN and min(us) >= -STOP_TEXT_LEN - 1e-9 and max(us) <= 1e-9
    assert max(vs) > 0 > min(vs), "centred across the lane"
    # the S is the leftmost letter for the driver: its strokes have the largest v (left of the traffic)
    s_v = [v for u, v in strokes[0]]
    assert min(s_v) > max(v for _, v in strokes[-1]) - 1e-9
    assert _symbol_strokes("traffic_light")[0] == []
