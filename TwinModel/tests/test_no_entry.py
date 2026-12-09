"""No-entry signs (``lanegraph._no_entry_signals``): R-101 at the exit of a one-way street.

A one-way residential street flows north into a two-way street (T junction). Drivers on the
two-way street must see a no-entry sign at the one-way street's exit, facing them: one sign, at
the end of the one-way road, oriented against its flow; the two-way street gets none.
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

from twinmodel import profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import OsmData, OsmNode, OsmWay
from twinmodel.lanegraph import build_lanegraph

ORIGIN = (37.7815, -122.4040)
BBOX = (37.7790, -122.4080, 37.7840, -122.4000)


def _t_junction(oneway_tags):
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
                            {"highway": "residential", "lanes": "2", "name": "Main"}))
    data.ways.append(OsmWay(2, [node(0.0, -250.0), node(0.0, -120.0), centre],
                            {"highway": "residential", "name": "Side", **oneway_tags}))
    with profiles.use("eu_dense"):
        return build_lanegraph(data, frame, BBOX, name="no_entry")


def test_one_way_street_gets_a_no_entry_sign_at_its_exit():
    m = _t_junction({"oneway": "yes", "lanes": "1"})
    signs = [s for s in m.signals if str(getattr(s.kind, "value", s.kind)) == "no_entry"]
    assert len(signs) == 1, [(s.kind, s.road_id) for s in m.signals]
    s = signs[0]
    x, y = s.position.x, s.position.y
    assert y > -40.0 and abs(x) < 10.0, (x, y)            # near the junction, on the side street
    # faces southbound (wrong-way) traffic: heading points south (-y)
    assert math.sin(s.heading) < -0.9, s.heading
    assert m.metadata["lanegraph"]["no_entry_signs"] == 1


def test_two_way_streets_get_none():
    m = _t_junction({"lanes": "2"})
    assert not [s for s in m.signals if str(getattr(s.kind, "value", s.kind)) == "no_entry"]


def test_exported_as_opendrive_type_267(tmp_path=None):
    import tempfile
    from pathlib import Path
    from twinmodel.export.xodr import export_xodr
    m = _t_junction({"oneway": "yes", "lanes": "1"})
    out = Path(tempfile.mkdtemp()) / "t.xodr"
    export_xodr(m, out)
    types = [sig.get("type") for sig in ET.parse(out).getroot().iter("signal")]
    assert "267" in types, types
