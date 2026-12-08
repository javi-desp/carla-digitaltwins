"""The sea around a coastal twin: water, port piers and beaches from OpenStreetMap.

The road/building download (ingest.osm) carries no coastline, so a coastal twin ends in flat
ground where the sea should be. This module fetches the coastline, piers, breakwaters and
beaches around the project bounds (once, pinned as ``sources/coast.json``) and turns them into
``sea.geojson`` in the model directory:

* ``sea``     the water polygon (OSM coastline: land on the left, water on the right), over the
              map and ``extent_m`` beyond it so the water reaches the horizon.
* ``pier``    decks over the water (``man_made=pier``; open ways buffered to their width).
* ``beach``   sand (``natural=beach``) on land.

``export.ue`` reads it: the ground slab drops to a seabed under the sea with a quay wall along
the coast, and a water surface (no collision) goes on top.
"""
from __future__ import annotations

import json
import logging
import time
import urllib.parse
import urllib.request
from pathlib import Path

from shapely.geometry import LineString, Point, Polygon, box, mapping, shape
from shapely.ops import linemerge, polygonize, unary_union

log = logging.getLogger("twinmodel.sea")

OVERPASS_URLS = ("https://overpass-api.de/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter",
                 "https://overpass.private.coffee/api/interpreter")
FETCH_MARGIN_M = 3000.0   # m of coastline fetched around the map
SEA_EXTENT_M = 2500.0     # m of water beyond the map edge (fog hides the end)
PIER_WIDTH_M = 2.5        # default width of an open pier/pontoon way
SEA_LEVEL_M = 0.0         # model z of the water (orthometric heights: mean sea level is 0)
QUAY_FREEBOARD_M = 0.8    # the water stays at least this far below the lowest quay edge


def _query(bbox):
    s, w, n, e = bbox
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    parts = [f'way["natural"="coastline"]{b};',
             f'way["man_made"~"^(pier|breakwater|groyne)$"]{b};',
             f'way["natural"="beach"]{b};', f'relation["natural"="beach"]{b};']
    return "[out:json][timeout:120];(" + "".join(parts) + ");out geom;"


def fetch_coast(bbox, margin_m=FETCH_MARGIN_M, retries=4):
    """Coastline/pier/beach elements around ``bbox`` (south, west, north, east)."""
    dlat = margin_m / 111_320.0
    dlon = margin_m / (111_320.0 * max(0.2, __import__("math").cos(__import__("math").radians(bbox[0]))))
    area = (bbox[0] - dlat, bbox[1] - dlon, bbox[2] + dlat, bbox[3] + dlon)
    q = _query(area)
    data = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for attempt in range(retries):
        for url in OVERPASS_URLS:
            try:
                req = urllib.request.Request(url, data=data, headers={"User-Agent": "carla-digitaltwins/sea"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    raw = json.loads(r.read().decode("utf-8"))
                if "elements" in raw:
                    raw["bbox"] = list(area)  # where the coastline is complete
                    return raw
            except Exception as exc:  # busy server, HTML error page, timeout
                last = exc
                log.warning("overpass %s: %s", url, exc)
        time.sleep(10 * 2 ** attempt)
    raise RuntimeError(f"coastline download failed: {last}")


def _ways(raw, frame):
    """(tags, LineString in model metres) for every way and every relation member."""
    out = []
    for e in raw.get("elements", []):
        tags = e.get("tags", {})
        geoms = ([e["geometry"]] if "geometry" in e else
                 [m["geometry"] for m in e.get("members", []) if m.get("geometry")])
        for g in geoms:
            if len(g) < 2:
                continue
            x, y = frame.to_local([p["lon"] for p in g], [p["lat"] for p in g])
            out.append((tags, LineString(list(zip(map(float, x), map(float, y))))))
    return out


def sea_polygon(coastlines, region):
    """Water part of ``region``: split it along the coastlines and keep the faces on their
    right-hand side (OSM coastline convention). Faces vote with probe points 1 m either side
    of every coastline segment, so a face is water when most probes in it are water probes."""
    lines = [c.intersection(region) for c in coastlines]
    lines = [g for l in lines for g in getattr(l, "geoms", [l]) if g.geom_type == "LineString" and g.length > 0]
    if not lines:
        return Polygon()
    noded = unary_union(lines + [region.exterior])
    faces = list(polygonize(noded))
    votes = [0] * len(faces)
    from shapely.strtree import STRtree
    tree = STRtree(faces)
    for l in lines:
        coords = list(l.coords)
        for (x0, y0), (x1, y1) in zip(coords, coords[1:]):
            dx, dy = x1 - x0, y1 - y0
            n = (dx * dx + dy * dy) ** 0.5
            if n < 1e-6:
                continue
            mx, my, nx, ny = (x0 + x1) / 2, (y0 + y1) / 2, dy / n, -dx / n  # right-hand normal
            for sign in (1, -1):
                p = Point(mx + sign * nx, my + sign * ny)
                for i in tree.query(p):
                    if faces[i].contains(p):
                        votes[i] += sign
    water = [f for f, v in zip(faces, votes) if v > 0]
    return unary_union(water) if water else Polygon()


FILL_KINDS = {"ground", "lawn", "quay"}  # SimDrive: trimmed to the coastline (plazas are mapped: they win)


def build_sea(raw, frame, model, extent_m=SEA_EXTENT_M):
    """``sea.geojson`` features for ``model`` (a TwinModel) from a coast download."""
    ways = _ways(raw, frame)
    cover = unary_union([s.geometry for s in model.surfaces])
    minx, miny, maxx, maxy = cover.bounds
    region = box(minx - extent_m, miny - extent_m, maxx + extent_m, maxy + extent_m)
    if raw.get("bbox"):
        # outside the download the coastline stops: its loose ends would not split the region
        s, w, n, e = raw["bbox"]
        x, y = frame.to_local([w, e, e, w], [s, s, n, n])
        region = region.intersection(Polygon(list(zip(map(float, x), map(float, y))))).envelope
    coast = [l for t, l in ways if t.get("natural") == "coastline"]
    merged = linemerge(coast) if coast else None
    coast = list(getattr(merged, "geoms", [merged])) if merged is not None else []
    sea = sea_polygon(coast, region)
    # SimDrive: fill surfaces (ground fill, lawn, plaza / quay fill) never win over the water:
    # the ground fill reached 20 m out around the marina piers, over the boats, and the water
    # under it was dropped. They are trimmed to the coastline instead (model saved by the caller)
    trimmed = 0
    if not sea.is_empty:
        from .model import Surface
        kept = []
        for srf in model.surfaces:
            if srf.kind in FILL_KINDS and srf.geometry.intersects(sea):
                g = srf.geometry.difference(sea).buffer(0)
                trimmed += 1
                for k, part in enumerate(getattr(g, "geoms", [g])):
                    if part.geom_type == "Polygon" and part.area >= 2.0:
                        kept.append(Surface(id=f"{srf.id}_c{k}", kind=srf.kind, geometry=part, z_offset=srf.z_offset,
                                            source=srf.source, confidence=srf.confidence, tags=dict(srf.tags)))
                continue
            kept.append(srf)
        model.surfaces = kept
        cover = unary_union([s.geometry for s in model.surfaces])
    model.metadata.setdefault("sea", {})["fill_surfaces_trimmed"] = trimmed
    # the twin's own surfaces always win over the coastline (a mapped quay or promenade that
    # OSM's coastline cuts through stays land)
    sea = sea.difference(cover.buffer(0.5)).buffer(0)
    feats = []
    if not sea.is_empty:
        feats.append({"type": "Feature", "geometry": mapping(sea), "properties": {"kind": "sea"}})
    piers = []
    for t, l in ways:
        mm = t.get("man_made")
        if mm == "pier":
            closed = l.is_ring or (len(l.coords) > 3 and Point(l.coords[0]).distance(Point(l.coords[-1])) < 0.1)
            try:
                w = float(str(t.get("width", "")).replace(",", ".").split()[0])
            except (ValueError, IndexError):
                w = PIER_WIDTH_M
            g = Polygon(l.coords) if closed else l.buffer(w / 2, cap_style=2, join_style=2)
            piers.append(g)
    if piers:
        pier = unary_union(piers).intersection(sea.buffer(1.0)).buffer(0)
        for p in getattr(pier, "geoms", [pier]):
            if p.geom_type == "Polygon" and p.area > 2:
                feats.append({"type": "Feature", "geometry": mapping(p), "properties": {"kind": "pier"}})
    beaches = []
    for t, l in ways:
        if t.get("natural") == "beach" and len(l.coords) > 3:
            beaches.append(Polygon(l.coords).buffer(0))
    if beaches:
        beach = unary_union(beaches).difference(sea).difference(cover).buffer(0)
        for p in getattr(beach, "geoms", [beach]):
            if p.geom_type == "Polygon" and p.area > 20:
                feats.append({"type": "Feature", "geometry": mapping(p), "properties": {"kind": "beach"}})
    # water level: mean sea level, but never above the lowest quay edge the map draws
    level = SEA_LEVEL_M
    if not sea.is_empty and model.elevation is not None:
        edge = sea.boundary.intersection(cover.buffer(1.0))
        pts = [edge.interpolate(d) for d in range(0, int(edge.length), 5)] if edge.length else []
        if pts:
            zs = model.sample_z([p.x for p in pts], [p.y for p in pts])
            level = min(level, float(min(zs)) - QUAY_FREEBOARD_M)
    log.info("sea: %.2f km2 of water, %d piers, %d beaches, water at z %.2f m",
             sea.area / 1e6, sum(f["properties"]["kind"] == "pier" for f in feats),
             sum(f["properties"]["kind"] == "beach" for f in feats), level)
    return {"type": "FeatureCollection", "properties": {"sea_level_m": level}, "features": feats}


def load_sea(model_dir):
    """(sea, piers, beaches, level) from ``<model_dir>/sea.geojson``, or None."""
    path = Path(model_dir) / "sea.geojson"
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    by = {"sea": [], "pier": [], "beach": []}
    for f in d["features"]:
        by.setdefault(f["properties"]["kind"], []).append(shape(f["geometry"]))
    return {"sea": unary_union(by["sea"]) if by["sea"] else Polygon(),
            "pier": unary_union(by["pier"]) if by["pier"] else Polygon(),
            "beach": unary_union(by["beach"]) if by["beach"] else Polygon(),
            "level": float(d.get("properties", {}).get("sea_level_m", SEA_LEVEL_M))}


# --------------------------------------------------------------------------- export (meshes)

SEABED_DEPTH_M = 4.0      # m below the water: a car that leaves the quay lands here
FAR_LAND_Z_M = 2.0        # m above the water: quays and land outside the map
FAR_LAND_BLEND_M = 200.0  # m over which the ground leaves the map datum for FAR_LAND_Z_M
PIER_DECK_M = 1.0         # m above the water
PIER_THICKNESS_M = 1.2    # m of pier side down from the deck


def ground_z(model, slab_bounds, level):
    """z(x, y) for the ground slab and the land around it: the map datum on the slab, fading to
    ``level + FAR_LAND_Z_M`` outside it (the DEM ends at the map edge and repeats its edge row,
    which would put a 10 m plateau in the port)."""
    import numpy as np
    minx, miny, maxx, maxy = slab_bounds

    def z(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        dx = np.maximum(np.maximum(minx - x, x - maxx), 0.0)
        dy = np.maximum(np.maximum(miny - y, y - maxy), 0.0)
        t = np.clip(np.hypot(dx, dy) / FAR_LAND_BLEND_M, 0.0, 1.0)
        xc, yc = np.clip(x, minx, maxx), np.clip(y, miny, maxy)
        return (1 - t) * np.asarray(model.sample_z(xc, yc), dtype=np.float64) + t * (level + FAR_LAND_Z_M)
    return z


def add_sea_meshes(mb, model, sea_info, slab, tile_m, drop, grid, add_wall_ring, tiles_of,
                   grid_split, triangulate_polygon, polygons):
    """Water, seabed, piers, beaches, quay walls and the land around the map.

    Returns ``(land, z)``: the slab part the caller still covers with the ground plane, and
    the height function to use for it. ``mb(layer, kind, tile)`` is export.ue's builder."""
    import numpy as np
    from shapely.geometry.polygon import orient

    sea, level = sea_info["sea"], sea_info["level"]
    region = sea.envelope.union(slab).envelope
    z = ground_z(model, slab.bounds, level)
    land = slab.difference(sea).buffer(0)
    far = region.difference(slab).difference(sea).buffer(0)
    stats = {}

    def flat(kind, geom, zz, tile_size, cell=None):
        n = 0
        for tile, piece in tiles_of(geom, tile_size):
            b = mb(0, kind, tile)
            for poly in (grid_split(piece, cell) if cell else polygons(piece)):
                verts, faces = triangulate_polygon(poly)
                if len(faces) == 0:
                    continue
                h = zz(verts[:, 0], verts[:, 1]) if callable(zz) else np.full(len(verts), zz)
                base0 = b.add_vertices(np.column_stack([verts, h]))
                b.add_faces(kind, faces, base0)
                n += len(faces)
        return n

    big = tile_m * 4
    stats["water"] = flat("water", sea, level, big)
    stats["seabed"] = flat("seabed", sea, level - SEABED_DEPTH_M, big)
    stats["farland"] = flat("farland", far, lambda x, y: z(x, y) - drop, big, grid)
    # quay walls: every edge of the water that is not the region's rim, facing the water
    rim = region.exterior.buffer(0.5)
    n_wall = 0
    for poly in polygons(orient(sea, 1.0) if sea.geom_type == "Polygon" else sea):
        poly = orient(poly, 1.0)
        for ring in [poly.exterior, *poly.interiors]:
            line = LineString(ring.coords).difference(rim)
            for seg in getattr(line, "geoms", [line]):
                if seg.geom_type != "LineString" or seg.length < 0.5:
                    continue
                seg = seg.segmentize(grid)
                xy = np.asarray(seg.coords)[:, :2]
                top = z(xy[:, 0], xy[:, 1]) - drop + 0.3
                n_wall += add_wall_ring(mb(0, "riser", (0, 0)), seg, top,
                                        np.full(len(xy), level - SEABED_DEPTH_M), outward_right=False)
    stats["quay_faces"] = n_wall
    # piers: decks over the water, with their sides
    pier = sea_info["pier"].difference(land.union(far).buffer(0.2)) if not sea_info["pier"].is_empty else sea_info["pier"]
    if not pier.is_empty:
        stats["pier"] = flat("pier", pier, level + PIER_DECK_M, tile_m)
        for poly in polygons(pier):
            poly = orient(poly, 1.0)
            for ring in [poly.exterior, *poly.interiors]:
                xy = np.asarray(ring.coords)[:, :2]
                add_wall_ring(mb(0, "pier", (0, 0)), LineString(xy),
                              np.full(len(xy), level + PIER_DECK_M),
                              np.full(len(xy), level + PIER_DECK_M - PIER_THICKNESS_M), outward_right=True)
    beach = sea_info["beach"]
    if not beach.is_empty:
        stats["beach"] = flat("beach", beach.intersection(region), lambda x, y: z(x, y) - drop + 0.05,
                              tile_m, grid)
    log.info("sea meshes: %s", stats)
    return land, z
