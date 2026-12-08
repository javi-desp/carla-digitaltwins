"""OpenStreetMap Simple 3D Buildings (``building:part``) as meshes, for the landmarks step.

OSM contributors model monuments and many other buildings as parts with real heights
(``height`` / ``min_height``), roof shapes (``roof:shape`` dome, onion, gabled, hipped, pyramidal,
skillion, round), roof heights and colours. The procedural generator only extrudes the outline,
so a cathedral becomes a box; drawing its parts the way the OSM 3D viewers do (F4, OSM
Buildings) gives its real silhouette: the domes on their drums, the towers, the nave roofs.

``fetch_parts(bbox)`` downloads the parts (pinned by the caller as ``sources/building_parts.json``);
``build_parts(raw, frame, model)`` returns {material key: MeshBuilder} per outline building, the
outline OSM ids to replace, and the materials (tinted CARLA masters) the meshes use.
Spec: https://wiki.openstreetmap.org/wiki/Simple_3D_Buildings
"""
from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

OVERPASS_URLS = ("https://overpass-api.de/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter")
LEVEL_M = 3.0
MONUMENT_BUILDINGS = {"church", "cathedral", "chapel", "basilica", "castle", "fort", "tower", "bell_tower",
                      "monastery", "convent", "temple", "mosque", "synagogue", "shrine", "ruins"}
SINK = 0.4

# ---------------------------------------------------------------------------- colours

NAMED = {"white": "#f0eee8", "black": "#2a2a2a", "grey": "#9a9a9a", "gray": "#9a9a9a",
         "silver": "#c0c0c0", "red": "#a8432f", "maroon": "#7a2e22", "brown": "#7b5236",
         "beige": "#dccaa5", "tan": "#cdb48a", "cream": "#ece2c6", "yellow": "#e3cf7a",
         "orange": "#d9893f", "pink": "#dba7a0", "blue": "#3858a8", "lightblue": "#a9c4e6",
         "green": "#5f8f6a", "darkgreen": "#3f5f45", "gold": "#c8a24a", "copper": "#5f9f8a",
         "sandstone": "#d6bf94", "stone": "#cfc3a8", "terracotta": "#b05a35"}
# palettes: a handful of tinted materials instead of one per colour
WALL_PALETTE = {"stone": "#d6c6a4", "white": "#eeeae0", "ochre": "#d4a86a", "terracotta": "#b5653f",
                "grey": "#9c9a96", "brick": "#9a4a32", "yellow": "#e3cf7a", "pink": "#d9a8a0",
                "dark": "#55524e"}
ROOF_PALETTE = {"terracotta": "#a5532f", "grey": "#6e6e70", "dark": "#3f3d44", "blue": "#3858a8",
                "lightblue": "#a9c4e6", "white": "#e8e8e8", "green": "#5f8f6a", "gold": "#c8a24a",
                "stone": "#c9b994"}


def _rgb(s):
    if not s:
        return None
    s = str(s).strip().lower().replace(" ", "")
    s = NAMED.get(s, s)
    m = re.fullmatch(r"#?([0-9a-f]{6}|[0-9a-f]{3})", s)
    if not m:
        return None
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def _bucket(rgb, palette, default):
    if rgb is None:
        return default
    return min(palette, key=lambda k: sum((a - b) ** 2 for a, b in zip(_rgb(palette[k]), rgb)))


WINDOW_TEXTURE = "/Game/Carla/Static/Building/Twins/Shared/T_TwinWindowBay"
# Alicante's monuments are warm golden sandstone (San Nicolás, Santa María, the town hall)
STONE_TINT = {"stone": (0.80, 0.66, 0.44), "white": (0.86, 0.80, 0.68), "ochre": (0.80, 0.60, 0.36)}
BAY_W, BAY_H = 3.5, 3.0  # m of facade per texture repeat: one window per bay and floor


def materials():
    """Material key -> how place_landmarks builds it (tinted M_GeneralMaster instances):
    stone ashlar (Facade04) for monuments, a window bay texture for the rest, tiled roofs."""
    out = {}
    for k, h in WALL_PALETTE.items():
        # walls use the mesh UVs (metres along the wall x metres above the street), not the
        # masters' top-down world projection, which smears any facade into vertical streaks
        stone = STONE_TINT.get(k, _rgb(h))
        out["s3db_stone_" + k] = {"parent": "Facade/MI_Facade04", "uv": True, "scale": [1 / 3.0, 1 / 3.0],
                                  "tint": stone, "tint_intensity": 0.65}
        # the plaster colour is painted into each bucket's texture: no runtime tint, so the glass
        # stays dark and the shutters keep their colour
        out["s3db_wall_" + k] = {"parent": "Ground/MI_Dirt", "texture_path": WINDOW_TEXTURE + "_" + k, "uv": True,
                                 "scale": [1.0 / BAY_W, 1.0 / BAY_H], "tint_intensity": 0.0}
    for k, h in ROOF_PALETTE.items():
        out["s3db_roof_" + k] = {"parent": "Ground/MI_Dirt", "texture": "Sidewalk/Textures/T_floor_tiles_09_diff",
                                 "tint": _rgb(h), "tint_intensity": 0.8}
    return out


# ---------------------------------------------------------------------------- download

def fetch_parts(bbox, retries=4):
    s, w, n, e = bbox
    b = f"({s:.5f},{w:.5f},{n:.5f},{e:.5f})"
    q = f'[out:json][timeout:120];(way["building:part"]{b};relation["building:part"]{b};);out geom;'
    data = urllib.parse.urlencode({"data": q}).encode()
    last = None
    for attempt in range(retries):
        for url in OVERPASS_URLS:
            try:
                req = urllib.request.Request(url, data=data, headers={"User-Agent": "carla-digitaltwins/s3db"})
                with urllib.request.urlopen(req, timeout=200) as r:
                    raw = json.loads(r.read().decode("utf-8"))
                if "elements" in raw:
                    raw["bbox"] = list(bbox)
                    return raw
            except Exception as exc:
                last = exc
        time.sleep(10 * 2 ** attempt)
    raise RuntimeError(f"building parts download failed: {last}")


# ---------------------------------------------------------------------------- geometry

def _num(v, default=None):
    try:
        return float(str(v).replace(",", ".").replace("m", "").strip().split()[0])
    except (TypeError, ValueError, IndexError):
        return default


class Mesh:
    """Flat-shaded triangle soup with metric UVs, written into an export MeshBuilder."""

    def __init__(self):
        self.tris = []
        self.zref = []  # per triangle: wall UV height is measured from here (floors line up)
        self.cur_zref = 0.0

    def tri(self, a, b, c):
        self.tris.append((a, b, c))
        self.zref.append(self.cur_zref)

    def quad(self, a, b, c, d):
        self.tri(a, b, c)
        self.tri(a, c, d)

    def into(self, mb):
        if not self.tris:
            return
        t = np.asarray(self.tris, dtype=np.float64)  # (n, 3, 3)
        zr = np.asarray(self.zref, dtype=np.float64)
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        L = np.linalg.norm(n, axis=1)
        keep = L > 1e-9
        t, n, zr = t[keep], n[keep] / L[keep][:, None], zr[keep]
        pos = t.reshape(-1, 3)
        nrm = np.repeat(n, 3, axis=0)
        # UVs: walls (|nz| small) along the horizontal direction x height, roofs planar
        horiz = np.abs(n[:, 2]) < 0.5
        uv = np.empty((len(pos), 2))
        tang = np.column_stack([-n[:, 1], n[:, 0]])
        tang /= np.maximum(np.linalg.norm(tang, axis=1), 1e-9)[:, None]
        for i in range(len(t)):
            for k in range(3):
                p = t[i, k]
                uv[3 * i + k] = (p[0] * tang[i, 0] + p[1] * tang[i, 1], p[2] - zr[i]) if horiz[i] else (p[0], p[1])
        faces = np.arange(len(pos)).reshape(-1, 3)
        mb.add(pos, nrm, uv, faces)


def _tri_poly(poly):
    from twinmodel.export.mesh import triangulate_polygon
    v, f = triangulate_polygon(poly)
    return v, f


def walls(mesh, ring, zbot, ztop_fn):
    """Walls along a CCW ring from zbot up to ztop_fn(x, y) at each vertex (outward)."""
    xy = list(ring)
    for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
        if math.hypot(x1 - x0, y1 - y0) < 1e-6:
            continue
        t0, t1 = ztop_fn(x0, y0), ztop_fn(x1, y1)
        mesh.quad((x0, y0, zbot), (x1, y1, zbot), (x1, y1, t1), (x0, y0, t0))


def flat_cap(mesh, poly, z, up=True):
    v, f = _tri_poly(poly)
    for a, b, c in f:
        A, B, C = (*v[a], z), (*v[b], z), (*v[c], z)
        mesh.tri(A, B, C) if up else mesh.tri(A, C, B)


def heightfield_roof(mesh, poly, zfn, cell=1.0, frame_angle=0.0, through=None):
    """Roof surface z = zfn(x, y) over poly, triangulated on a grid aligned with frame_angle
    (radians) and passing through ``through`` (so a gable ridge falls on a grid line)."""
    from twinmodel.export.mesh import _grid_split
    ox, oy = through if through is not None else (poly.centroid.x, poly.centroid.y)
    deg = math.degrees(frame_angle)
    local = affinity.rotate(affinity.translate(poly, -ox, -oy), -deg, origin=(0, 0))
    ca, sa = math.cos(frame_angle), math.sin(frame_angle)
    for piece in _grid_split(local, cell):
        v, f = _tri_poly(piece)
        for a, b, c in f:
            pts = []
            for k in (a, b, c):
                lx, ly = v[k]
                x, y = ox + lx * ca - ly * sa, oy + lx * sa + ly * ca
                pts.append((x, y, zfn(x, y)))
            mesh.tri(*pts)


def dome_roof(mesh, poly, z0, h, profile="dome", n_lat=10):
    """Dome over a (roughly convex) polygon: the outline scaled toward its centroid."""
    ring = list(orient(poly, 1.0).exterior.coords)[:-1]
    if len(ring) > 64:
        ring = list(orient(poly.simplify(0.2), 1.0).exterior.coords)[:-1]
    cx, cy = poly.centroid.x, poly.centroid.y

    def shape(t):  # t: 0 rim .. 1 top -> (scale, height fraction)
        if profile == "onion":
            s = (1 - t) ** 0.8 * (1 + 0.35 * math.sin(math.pi * min(1.0, t * 1.4)))
            return s, t
        phi = t * math.pi / 2
        return math.cos(phi), math.sin(phi)

    rings = []
    for i in range(n_lat + 1):
        s, zf = shape(i / n_lat)
        rings.append([(cx + (x - cx) * s, cy + (y - cy) * s, z0 + h * zf) for x, y in ring])
    for i in range(n_lat):
        r0, r1 = rings[i], rings[i + 1]
        for j in range(len(ring)):
            k = (j + 1) % len(ring)
            if i == n_lat - 1:
                mesh.tri(r0[j], r0[k], r1[j])
            else:
                mesh.quad(r0[j], r0[k], r1[k], r1[j])


def _axes(poly, tags):
    """(angle of the ridge, half width across it, half length along it) from the oriented
    bounding box; roof:orientation=across turns the ridge 90 degrees; roof:direction sets the
    downhill direction of a skillion (compass degrees)."""
    r = list(poly.minimum_rotated_rectangle.exterior.coords)
    e1 = (r[1][0] - r[0][0], r[1][1] - r[0][1])
    e2 = (r[2][0] - r[1][0], r[2][1] - r[1][1])
    l1, l2 = math.hypot(*e1), math.hypot(*e2)
    along, across = (e1, e2) if l1 >= l2 else (e2, e1)
    ang = math.atan2(along[1], along[0])
    hl, hw = max(l1, l2) / 2, min(l1, l2) / 2
    if tags.get("roof:orientation") == "across":
        ang += math.pi / 2
        hl, hw = hw, hl
    return ang, hw, hl


def part_mesh(mesh_wall, mesh_roof, poly, tags, z_ground):
    height = _num(tags.get("height"))
    levels = _num(tags.get("building:levels"))
    if height is None:
        height = (levels or 3) * LEVEL_M
    min_h = _num(tags.get("min_height"))
    if min_h is None:
        min_lv = _num(tags.get("building:min_level"))
        min_h = (min_lv or 0) * LEVEL_M
    shape = (tags.get("roof:shape") or "flat").lower()
    if shape in ("cone",):
        shape = "pyramidal"
    if shape in ("half-hipped", "gambrel", "mansard", "saltbox"):
        shape = "hipped"
    mesh_wall.cur_zref = z_ground  # window rows counted from the street
    ang, hw, hl = _axes(poly, tags)
    rh = _num(tags.get("roof:height"))
    if rh is None and shape != "flat":
        rh = {"dome": min(hw, hl), "onion": 1.6 * min(hw, hl), "round": hw,
              "pyramidal": min(hw, hl) * 1.2}.get(shape, min(3.0, hw))
    rh = 0.0 if shape == "flat" else min(rh, max(0.1, height - min_h))
    base = z_ground + min_h
    if min_h <= 0.0:
        base -= SINK
    top = z_ground + height - rh
    poly = orient(poly, 1.0)
    ring = list(poly.exterior.coords)
    cx, cy = poly.centroid.x, poly.centroid.y
    ca, sa = math.cos(ang), math.sin(ang)

    def perp(x, y):  # signed distance across the ridge
        return -(x - cx) * sa + (y - cy) * ca

    def along(x, y):
        return (x - cx) * ca + (y - cy) * sa

    if shape == "flat" or rh <= 0.05:
        walls(mesh_wall, ring, base, lambda x, y: top)
        flat_cap(mesh_roof, poly, top)
        return
    if shape in ("dome", "onion"):
        walls(mesh_wall, ring, base, lambda x, y: top)
        dome_roof(mesh_roof, poly, top, rh, shape)
        return
    if shape == "pyramidal":
        walls(mesh_wall, ring, base, lambda x, y: top)
        pts = ring[:-1]
        for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]):
            mesh_roof.tri((x0, y0, top), (x1, y1, top), (cx, cy, top + rh))
        return
    if shape == "gabled":
        def z(x, y):
            return top + rh * max(0.0, 1.0 - abs(perp(x, y)) / max(hw, 0.1))
    elif shape == "hipped":
        def z(x, y):
            return top + rh * max(0.0, min(1.0 - abs(perp(x, y)) / max(hw, 0.1),
                                           (hl - abs(along(x, y))) / max(hw, 0.1)))
    elif shape == "round":
        def z(x, y):
            u = min(1.0, abs(perp(x, y)) / max(hw, 0.1))
            return top + rh * math.sqrt(max(0.0, 1.0 - u * u))
    elif shape == "skillion":
        d = _num(tags.get("roof:direction"))
        if d is not None:  # compass degrees, the direction the roof faces (downhill)
            dx, dy = math.sin(math.radians(d)), math.cos(math.radians(d))
        else:
            dx, dy = -sa, ca
        proj = [(x - cx) * dx + (y - cy) * dy for x, y in ring]
        lo, hi = min(proj), max(proj)

        def z(x, y):
            t = ((x - cx) * dx + (y - cy) * dy - lo) / max(hi - lo, 0.1)
            return top + rh * (1.0 - t)
    else:  # unknown shape: flat
        walls(mesh_wall, ring, base, lambda x, y: top)
        flat_cap(mesh_roof, poly, top)
        return
    dense = list(LineString(ring).segmentize(1.0).coords)
    walls(mesh_wall, dense, base, z)
    heightfield_roof(mesh_roof, poly, z, cell=1.0 if shape != "round" else 0.6, frame_angle=ang, through=(cx, cy))


def build_parts(raw, frame, model):
    """{outline osm id: {material key: Mesh}} for every outline building with parts."""
    blds = [b for b in model.buildings if b.footprint is not None and not b.footprint.is_empty and b.osm_id]
    tree = STRtree([b.footprint for b in blds])
    out = {}
    n_parts = 0
    for e in raw.get("elements", []):
        if e["type"] != "way" or len(e.get("geometry", [])) < 4:
            continue
        tags = e.get("tags", {})
        if tags.get("building:part") in ("no",) or _num(tags.get("height"), 1.0) <= 0.0:
            continue
        x, y = frame.to_local([p["lon"] for p in e["geometry"]], [p["lat"] for p in e["geometry"]])
        poly = Polygon(list(zip(map(float, x), map(float, y)))).buffer(0)
        if poly.is_empty or poly.area < 1.0:
            continue
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        c = poly.representative_point()
        owner = next((blds[i] for i in tree.query(c) if blds[i].footprint.buffer(0.5).contains(c)), None)
        if owner is None:
            continue
        sx, sy = poly.exterior.xy
        zg = float(np.min(model.sample_z(np.asarray(sx), np.asarray(sy))))
        shape = (tags.get("roof:shape") or "flat").lower()
        ot = owner.tags or {}
        monument = (ot.get("building") in MONUMENT_BUILDINGS or ot.get("amenity") == "place_of_worship"
                    or ot.get("historic") or tags.get("man_made") == "tower" or shape in ("dome", "onion"))
        wall = ("s3db_stone_" if monument else "s3db_wall_") + _bucket(_rgb(tags.get("building:colour")), WALL_PALETTE, "stone")
        default_roof = {"dome": "stone", "onion": "stone", "flat": "grey"}.get(shape, "terracotta")
        roof = "s3db_roof_" + _bucket(_rgb(tags.get("roof:colour")), ROOF_PALETTE, default_roof)
        meshes = out.setdefault(int(owner.osm_id), {})
        part_mesh(meshes.setdefault(wall, Mesh()), meshes.setdefault(roof, Mesh()), poly, tags, zg)
        n_parts += 1
    return out, n_parts


def make_window_textures(folder):
    """One window bay texture per wall colour bucket; returns [(file name, asset path)]."""
    out = []
    for k, h in WALL_PALETTE.items():
        f = "T_TwinWindowBay_%s.png" % k
        make_window_texture(folder / f, plaster=tuple(int(255 * c) for c in _rgb(h)))
        out.append((f, WINDOW_TEXTURE + "_" + k))
    return out


def make_window_texture(path, px=1024, plaster=(222, 222, 222)):
    """The facade bay texture: plaster, a framed window with open shutters and a stone sill,
    BAY_W x BAY_H metres per repeat (light: M_GeneralMaster's tint colours the plaster)."""
    from PIL import Image, ImageDraw, ImageFilter
    W, H = px, int(px * BAY_H / BAY_W)
    rng = np.random.default_rng(7)
    base = np.tile(np.asarray(plaster, dtype=np.float64), (H, W, 1))
    base += rng.normal(0, 6, (H, W, 1))  # plaster grain
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))
    d = ImageDraw.Draw(img)
    m = W / BAY_W  # pixels per metre
    def box(x0, y0, x1, y1, col):  # metres, y up from the floor
        d.rectangle([x0 * m, H - y1 * m, x1 * m, H - y0 * m], fill=col)
    cx, ww, wy0, wy1 = BAY_W / 2, 1.15, 0.85, 2.45
    box(cx - ww / 2 - 0.12, wy0 - 0.08, cx + ww / 2 + 0.12, wy1 + 0.18, (238, 234, 222))  # stone surround
    box(cx - ww / 2 - 0.45, wy0, cx - ww / 2 - 0.05, wy1, (82, 98, 74))   # shutters (green)
    box(cx + ww / 2 + 0.05, wy0, cx + ww / 2 + 0.45, wy1, (82, 98, 74))
    box(cx - ww / 2, wy0, cx + ww / 2, wy1, (34, 40, 48))                  # glass
    box(cx - 0.03, wy0, cx + 0.03, wy1, (200, 196, 186))                   # mullion
    box(cx - ww / 2, (wy0 + wy1) / 2 + 0.3, cx + ww / 2, (wy0 + wy1) / 2 + 0.35, (200, 196, 186))
    box(cx - ww / 2 - 0.2, wy0 - 0.14, cx + ww / 2 + 0.2, wy0 - 0.02, (205, 200, 188))  # sill
    box(0, BAY_H - 0.08, BAY_W, BAY_H, (205, 200, 188))                    # floor cornice line
    img.save(path)
    return path
