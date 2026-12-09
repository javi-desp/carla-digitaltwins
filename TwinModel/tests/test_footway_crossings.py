"""Crossings mapped only as a ``footway=crossing`` way (``lanegraph.promote_footway_crossings``).

OSM often draws the footpath across the road and leaves the node it shares with the carriageway
untagged. That node must become a ``highway=crossing`` so the crossing (and its zebra) is built.
"""
from __future__ import annotations

from twinmodel import profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import OsmData, OsmNode, OsmWay
from twinmodel.lanegraph import build_lanegraph, promote_footway_crossings

ORIGIN = (37.7815, -122.4040)
BBOX = (37.7790, -122.4080, 37.7840, -122.4000)


def _street_with_footway_crossing(node_tags=None, way_tags=None):
    frame = LocalFrame(*ORIGIN)
    data = OsmData()
    data.bbox_swne = BBOX
    nid = [0]

    def node(x, y, tags=None):
        nid[0] += 1
        lon, lat = frame.to_wgs84(x, y)
        data.nodes[nid[0]] = OsmNode(nid[0], float(lat), float(lon), dict(tags or {}))
        return nid[0]

    shared = node(0.0, 0.0, node_tags)
    data.ways.append(OsmWay(1, [node(-250.0, 0.0), node(-60.0, 0.0), shared, node(60.0, 0.0), node(250.0, 0.0)],
                            {"highway": "residential", "lanes": "2", "name": "Calle"}))
    tags = {"highway": "footway", "footway": "crossing", "crossing": "uncontrolled"}
    tags.update(way_tags or {})
    data.ways.append(OsmWay(2, [node(0.0, -9.0), shared, node(0.0, 9.0)], tags))
    return frame, data, shared


def test_the_shared_node_becomes_a_crossing():
    _, data, shared = _street_with_footway_crossing()
    with profiles.use("eu_dense"):
        n = promote_footway_crossings(data, profiles.get().lane.drivable_classes)
    assert n == 1
    t = data.nodes[shared].tags
    assert t["highway"] == "crossing" and t["crossing"] == "uncontrolled" and t["crossing:inferred"] == "footway"


def test_a_node_with_its_own_highway_tag_is_left_alone():
    _, data, shared = _street_with_footway_crossing(node_tags={"highway": "traffic_signals"})
    with profiles.use("eu_dense"):
        assert promote_footway_crossings(data, profiles.get().lane.drivable_classes) == 0
    assert data.nodes[shared].tags == {"highway": "traffic_signals"}


def test_the_lane_graph_builds_the_crossing():
    frame, data, _ = _street_with_footway_crossing()
    with profiles.use("eu_dense"):
        m = build_lanegraph(data, frame, BBOX, name="footway_crossing")
    kinds = [str(getattr(s.kind, "value", s.kind)) for s in m.signals]
    assert "crosswalk" in kinds, kinds
    assert m.metadata["lanegraph"]["crossings_from_footways"] == 1
