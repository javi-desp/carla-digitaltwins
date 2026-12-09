"""Street-light layout for a twin: one lamp post every --spacing metres along each kerb between a
carriageway and a sidewalk, set back into the sidewalk and facing the road.

The baked twins have no light sources at all (CARLA's light manager reports 0 lights), so a night
drive shows only traffic lights and headlights. This writes the positions; ue/place_street_lights.py
spawns CARLA's BP_StreetLight there (which the light manager switches with the time of day).

    python tools/street_lights.py projects/alicante [--spacing 25] [--out street_lights.json]

Output: JSON list of {"id", "x", "y", "z", "yaw"} in CARLA coordinates (metres, degrees; y and yaw
mirrored from the model's east-north frame), plus a summary on stdout.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, shape
from shapely.ops import unary_union
from shapely.prepared import prep
from shapely.strtree import STRtree


def load(model_dir: Path, name: str):
    return json.loads((model_dir / f"{name}.geojson").read_text(encoding="utf-8"))["features"]


def height_sampler(npz: Path):
    if not npz.exists():
        return lambda x, y: 0.0  # built without a DEM (a flat synthetic map such as the SimDrive circuit)
    e = np.load(npz)
    z, x0, y0, dx, dy = e["z"], float(e["x0"]), float(e["y0"]), float(e["dx"]), float(e["dy"])

    def h(x, y):
        c, r = (x - x0) / dx, (y - y0) / dy
        c0 = int(np.clip(math.floor(c), 0, z.shape[1] - 2))
        r0 = int(np.clip(math.floor(r), 0, z.shape[0] - 2))
        fc, fr = min(max(c - c0, 0.0), 1.0), min(max(r - r0, 0.0), 1.0)
        top = z[r0, c0] * (1 - fc) + z[r0, c0 + 1] * fc
        bot = z[r0 + 1, c0] * (1 - fc) + z[r0 + 1, c0 + 1] * fc
        return float(top * (1 - fr) + bot * fr)
    return h


def layout(model_dir: Path, spacing=25.0, setback=0.6, min_gap=12.0, crossing_clear=5.0,
           building_clear=0.8):
    surfaces = load(model_dir, "surfaces")
    by_kind = {}
    for f in surfaces:
        by_kind.setdefault(f["properties"]["kind"], []).append(shape(f["geometry"]))
    drivable = unary_union(by_kind.get("drivable", []) + by_kind.get("parking", []))
    sidewalk = unary_union(by_kind.get("sidewalk", []))
    crossing = unary_union(by_kind.get("crossing", [])).buffer(crossing_clear)
    junctions = unary_union([shape(f["geometry"]) for f in load(model_dir, "junctions")
                             if f["geometry"] and f["geometry"]["coordinates"]])
    buildings = [shape(f["geometry"]).buffer(building_clear) for f in load(model_dir, "buildings")]
    btree = STRtree(buildings)
    h = height_sampler(model_dir / "elevation.npz")

    # preparadas y con el buffer hecho una vez: antes se recalculaba el buffer de todo el mapa por
    # cada farola candidata (horas en los mapas grandes)
    drivable_p = prep(drivable)
    sidewalk_p = prep(sidewalk.buffer(0.2))
    crossing_p = prep(crossing)
    junctions_p = prep(junctions.buffer(1.0))
    grid = {}  # celdas de min_gap con las farolas ya puestas

    lamps, placed = [], []
    skipped = {"crossing": 0, "junction": 0, "building": 0, "not_sidewalk": 0, "too_close": 0}
    for f in load(model_dir, "curbs"):
        p = f["properties"]
        sides = {p.get("low_side_kind"), p.get("high_side_kind")}
        if not ({"drivable", "road"} & sides and "sidewalk" in sides):
            continue
        line = LineString([c[:2] for c in f["geometry"]["coordinates"]])
        if line.length < spacing / 2:
            continue
        kerb_h = float(p.get("height") or 0.15)
        s = spacing / 2
        while s < line.length:
            a, b = line.interpolate(max(0.0, s - 0.5)), line.interpolate(min(line.length, s + 0.5))
            tx, ty = b.x - a.x, b.y - a.y
            n = math.hypot(tx, ty) or 1.0
            nx, ny = -ty / n, tx / n  # left normal
            c = line.interpolate(s)
            road_left = drivable_p.contains(Point(c.x + nx, c.y + ny))
            road_right = drivable_p.contains(Point(c.x - nx, c.y - ny))
            s += spacing
            if road_left == road_right:
                skipped["not_sidewalk"] += 1
                continue
            side = 1.0 if road_left else -1.0  # +1: road on the left
            lx, ly = c.x - side * nx * setback, c.y - side * ny * setback
            pt = Point(lx, ly)
            if not sidewalk_p.contains(pt):
                skipped["not_sidewalk"] += 1
                continue
            if crossing_p.contains(pt):
                skipped["crossing"] += 1
                continue
            if junctions_p.contains(pt):
                skipped["junction"] += 1
                continue
            if any(buildings[i].contains(pt) for i in btree.query(pt)):
                skipped["building"] += 1
                continue
            gx, gy = int(lx // min_gap), int(ly // min_gap)
            if any(math.hypot(lx - qx, ly - qy) < min_gap
                   for dx in (-1, 0, 1) for dy in (-1, 0, 1) for qx, qy in grid.get((gx + dx, gy + dy), ())):
                skipped["too_close"] += 1
                continue
            placed.append((lx, ly))
            grid.setdefault((gx, gy), []).append((lx, ly))
            # facing the road, in CARLA's frame (y mirrored, so the yaw changes sign)
            yaw_enu = math.degrees(math.atan2(side * ny, side * nx))
            lamps.append({"id": "SL_%04d" % len(lamps), "x": round(lx, 3), "y": round(-ly, 3),
                          "z": round(h(lx, ly) + kerb_h, 3), "yaw": round(-yaw_enu, 2)})
    return lamps, skipped


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--spacing", type=float, default=25.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    project = Path(a.project)
    name = json.loads((project / "project.json").read_text(encoding="utf-8"))["name"]
    model_dir = project / "build" / "model" / f"{name}.twin"
    lamps, skipped = layout(model_dir, spacing=a.spacing)
    out = Path(a.out) if a.out else project / "build" / "model" / "street_lights.json"
    out.write_text(json.dumps(lamps, indent=0), encoding="utf-8")
    print(f"{len(lamps)} street lights -> {out}; skipped {skipped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
