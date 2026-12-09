"""Roundabout entries give way to the ring (``lanegraph._unsignalised_control``, rule "roundabout").

A tertiary ring with four primary avenues entering it: the avenues outrank the ring, which used to
give them the priority sign and the ring the yield -- the reverse of the law. Every entry must get a
yield and the ring no sign.
"""
from __future__ import annotations

import math

from twinmodel import profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import OsmData, OsmNode, OsmWay
from twinmodel.lanegraph import build_lanegraph

ORIGIN = (37.7815, -122.4040)
BBOX = (37.7790, -122.4080, 37.7840, -122.4000)


def _roundabout(R=30.0, ring_class="tertiary"):
    frame = LocalFrame(*ORIGIN)
    d = OsmData()
    d.bbox_swne = BBOX
    nid = [0]

    def node(x, y):
        nid[0] += 1
        lon, lat = frame.to_wgs84(x, y)
        d.nodes[nid[0]] = OsmNode(nid[0], float(lat), float(lon))
        return nid[0]

    ring = [node(R * math.cos(math.radians(a)), R * math.sin(math.radians(a))) for a in range(0, 360, 15)]
    d.ways.append(OsmWay(1, ring + [ring[0]], {"highway": ring_class, "junction": "roundabout", "lanes": "2"}))
    for k, a in enumerate((0, 90, 180, 270)):
        x, y = R * math.cos(math.radians(a)), R * math.sin(math.radians(a))
        d.ways.append(OsmWay(10 + k, [node(x * 8, y * 8), node(x * 3, y * 3), ring[a // 15]],
                             {"highway": "primary", "lanes": "2"}))
    with profiles.use("eu_dense"):
        return build_lanegraph(d, frame, BBOX, name="rb")


def test_entries_yield_and_the_ring_has_no_sign():
    m = _roundabout()
    roads = {r.id: r for r in m.roads}
    regulatory = [s for s in m.signals if str(getattr(s.kind, "value", s.kind)) in ("yield", "stop", "priority_road")]
    assert regulatory, "the entries must be signed"
    for s in regulatory:
        r = roads[s.road_id]
        assert r.tags.get("junction") not in ("roundabout", "circular"), "no sign on the ring"
        assert str(getattr(s.kind, "value", s.kind)) == "yield", (s.kind, r.highway)
    assert len(regulatory) == 4
    assert m.metadata["lanegraph"]["unsignalised_control_rules"].get("roundabout") == 4


def test_each_entry_gets_a_roundabout_sign_before_the_yield():
    m = _roundabout()
    kinds = [str(getattr(s.kind, "value", s.kind)) for s in m.signals]
    assert kinds.count("roundabout") == 4
    roads = {r.id: r for r in m.roads}
    for s in m.signals:
        if str(getattr(s.kind, "value", s.kind)) == "roundabout":
            r = roads[s.road_id]
            assert r.tags.get("junction") not in ("roundabout", "circular")
            assert 2.0 <= (r.length - s.s if s.orientation == "+" else s.s) <= 3.0


def test_small_roundabout_held_whole_by_one_junction():
    """A 20 m ring is absorbed into one junction: its arms are the only approaches. They used to fall
    back to the major/minor rule (the primary avenues got the priority sign); all must give way."""
    m = _roundabout(R=20.0)
    kinds = [str(getattr(s.kind, "value", s.kind)) for s in m.signals]
    assert kinds.count("yield") == 4 and "priority_road" not in kinds
    assert kinds.count("roundabout") == 4
