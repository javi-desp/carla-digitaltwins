"""Landmark buildings for a twin: simplified 3D silhouettes of a city's monuments (domes, bell
towers, a town hall's towers, a market's rotunda, a fountain) on their real OSM footprints.

The procedural building generator gives every footprint the same box with a facade, so a city's
monuments are not recognisable. A recipe (``authoring/landmarks.json``) names the footprint (OSM
way id) and the parts to add, at offsets in metres from the footprint centroid (east, north), so
one recipe works in every project that covers the building whatever its origin. This writes one
glb per (landmark, material) plus ``landmarks.json``; ``ue/place_landmarks.py`` imports them,
replaces the procedural building (``Bldg_<osm id>`` and ``Roof_<osm id>``) and saves the level.

    python tools/landmarks.py projects/alicante [--recipes authoring/landmarks.json] [--out DIR]

Recipe:
    {"id": "san_nicolas", "name": "Concatedral de San Nicolás", "osm_way": 83998999,
     "body": {"height": 18},                    # the footprint, extruded (stone)
     "parts": [{"type": "dome", "at": [0.7, -8.8], "radius": 8.5, "drum": 12, "lantern": 4,
                "material": "dome_blue"},
               {"type": "tower", "at": [-21, -19], "size": 7, "height": 38, "cap": 6}]}
    part types: tower (square, pyramid cap), dome (drum + dome + lantern), rotunda (cylinder +
    low dome), fountain (basin + water + column). "base": "body" (default) stands a part on the
    body's roof; "ground" on the ground. Fountains without a footprint use "lonlat": [lon, lat].

Photo facades (SimDrive, 12/2026, the idea of Murcia Driver's cathedral): a rectified photo of a facade
(``facade_photos`` list, independent of the recipes, so it also dresses a building made of OSM 3D parts):
    {"id": "ayuntamiento", "osm_way": 265207919, "texture": "textures/ayuntamiento_fachada.jpg",
     "from": [lon, lat], "to": [lon, lat], "height": 18.5, "credit": "author, licence, source"}
    a vertical quad just outside the footprint from ``from`` to ``to`` (the photo's left and right edges,
    projected onto the outline), from the ground to ``height`` m, carrying the whole texture. The texture
    path is relative to the recipe file.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon, shape
from shapely.geometry.polygon import orient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from twinmodel.export.mesh import triangulate_polygon  # noqa: E402
from twinmodel.export.ue import MeshBuilder, write_glb  # noqa: E402
from twinmodel.frame import LocalFrame  # noqa: E402
from twinmodel.model import TwinModel  # noqa: E402

SINK = 0.4  # m below the lowest ground sample, so no gap shows on a slope
COLORS = {"stone": (0.80, 0.70, 0.55), "dome_blue": (0.15, 0.35, 0.75), "water": (0.10, 0.30, 0.45),
          "roof": (0.55, 0.30, 0.22)}
# material key -> CARLA semantic folder (what ATagger reads)
SEMANTIC = {"stone": "Building", "dome_blue": "Building", "roof": "Building", "water": "Water"}


# --------------------------------------------------------------------------- primitives

def _quad(mb, a, b, c, d, n, uv):
    mb.add(np.array([a, b, c, d]), np.tile(n, (4, 1)), np.array(uv), np.array([[0, 1, 2], [0, 2, 3]]))


def walls(mb, ring, z0, z1):
    """Vertical walls along a CCW ring, facing outwards, metric UVs (along, height)."""
    xy = np.asarray(ring)[:, :2]
    s = 0.0
    for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 1e-6:
            continue
        n = np.array([(y1 - y0) / L, -(x1 - x0) / L, 0.0])  # right of the direction = outside
        _quad(mb, (x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1), n,
              [[s, 0], [s + L, 0], [s + L, z1 - z0], [s, z1 - z0]])
        s += L


def cap(mb, poly, z, up=True):
    verts, faces = triangulate_polygon(poly)
    if len(faces) == 0:
        return
    if not up:
        faces = faces[:, ::-1]
    mb.add(np.column_stack([verts, np.full(len(verts), z)]),
           np.tile([0.0, 0.0, 1.0 if up else -1.0], (len(verts), 1)), verts.copy(), faces)


def prism(mb, poly, z0, z1, top=True):
    poly = orient(poly, 1.0)
    walls(mb, list(poly.exterior.coords), z0, z1)
    for hole in poly.interiors:
        walls(mb, list(hole.coords), z0, z1)  # interiors are CW after orient(): face inwards
    if top:
        cap(mb, poly, z1)


def circle(cx, cy, r, n=32):
    return Polygon([(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n))
                    for k in range(n)])


def pyramid(mb, poly, z0, h):
    """Pyramid roof over a convex polygon (a tower's square)."""
    ring = list(orient(poly, 1.0).exterior.coords)[:-1]
    cx, cy = poly.centroid.x, poly.centroid.y
    apex = (cx, cy, z0 + h)
    for (x0, y0), (x1, y1) in zip(ring, ring[1:] + ring[:1]):
        e1 = np.array([x1 - x0, y1 - y0, 0.0])
        e2 = np.array([cx - x0, cy - y0, h])
        n = np.cross(e1, e2)
        n /= np.linalg.norm(n) or 1.0
        L = math.hypot(x1 - x0, y1 - y0)
        mb.add(np.array([(x0, y0, z0), (x1, y1, z0), apex]), np.tile(n, (3, 1)),
               np.array([[0, 0], [L, 0], [L / 2, h]]), np.array([[0, 1, 2]]))


def obelisk(mb, cx, cy, w0, w1, z0, z1):
    """Square shaft tapering from w0 to w1 wide between z0 and z1 (sides only)."""
    lo = [(cx + sx * w0 / 2, cy + sy * w0 / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    hi = [(cx + sx * w1 / 2, cy + sy * w1 / 2) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(4):
        j = (i + 1) % 4
        a, b, c, d = (*lo[i], z0), (*lo[j], z0), (*hi[j], z1), (*hi[i], z1)
        n = np.cross(np.subtract(b, a), np.subtract(d, a))
        n /= np.linalg.norm(n) or 1.0
        L = math.dist(lo[i], lo[j])
        _quad(mb, a, b, c, d, n, [[0, 0], [L, 0], [L, z1 - z0], [0, z1 - z0]])


def dome(mb, cx, cy, r, z0, height=None, n_lon=32, n_lat=10):
    """Half ellipsoid (radius r, ``height`` tall, default a hemisphere) standing on z0."""
    h = r if height is None else height
    pts, nrm, uvs = [], [], []
    for i in range(n_lat + 1):
        phi = (math.pi / 2) * i / n_lat  # 0 at the rim, pi/2 at the top
        for j in range(n_lon + 1):
            th = 2 * math.pi * j / n_lon
            x, y = r * math.cos(phi) * math.cos(th), r * math.cos(phi) * math.sin(th)
            z = h * math.sin(phi)
            pts.append((cx + x, cy + y, z0 + z))
            nv = np.array([x / r ** 2, y / r ** 2, z / h ** 2])
            nrm.append(nv / (np.linalg.norm(nv) or 1.0))
            uvs.append((th * r, phi * r))
    faces = []
    w = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j
            faces += [[a, b, c], [a, c, d]]
    mb.add(np.array(pts), np.array(nrm), np.array(uvs), np.array(faces))


# --------------------------------------------------------------------------- recipes

def _main_axis(poly):
    """Angle (rad) of the footprint's longest minimum-rectangle side, for aligning towers."""
    r = list(poly.minimum_rotated_rectangle.exterior.coords)
    (x0, y0), (x1, y1), (x2, y2) = r[0], r[1], r[2]
    if math.hypot(x1 - x0, y1 - y0) >= math.hypot(x2 - x1, y2 - y1):
        return math.atan2(y1 - y0, x1 - x0)
    return math.atan2(y2 - y1, x2 - x1)


def _square(cx, cy, size, ang):
    c, s, h = math.cos(ang), math.sin(ang), size / 2
    return Polygon([(cx + c * dx - s * dy, cy + s * dx + c * dy) for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))])


def build(recipe, model, frame, footprints):
    """mesh builders by material for one landmark, and what it replaces."""
    mbs = {}

    def mb(mat):
        return mbs.setdefault(mat, MeshBuilder())

    replaces = []
    if recipe.get("osm_way") is not None:
        fp = footprints.get(int(recipe["osm_way"]))
        if fp is None:
            return None
        replaces.append(int(recipe["osm_way"]))
        poly = fp
    else:
        lon, lat = recipe["lonlat"]
        x, y = frame.to_local(lon, lat)
        poly = circle(float(x), float(y), recipe.get("radius", 8.0))
    cx, cy = poly.centroid.x, poly.centroid.y
    sx, sy = poly.exterior.xy
    zs = np.asarray(model.sample_z(np.asarray(sx), np.asarray(sy)), dtype=float)
    z_ground = float(zs.min()) - SINK
    z_top_ground = float(zs.max())
    ang = _main_axis(poly)
    body = recipe.get("body")
    z_roof = z_top_ground
    if body:
        z_roof = z_top_ground + float(body["height"])
        prism(mb(body.get("material", "stone")), poly, z_ground, z_roof)
    for p in recipe.get("parts", []):
        px, py = cx + p["at"][0], cy + p["at"][1]
        z0 = z_roof if p.get("base", "body") == "body" and body else float(model.sample_z(px, py)) - SINK
        mat = p.get("material", "stone")
        t = p["type"]
        if t == "tower":
            sq = _square(px, py, p["size"], ang + math.radians(p.get("yaw", 0.0)))
            top = z_top_ground + p["height"]  # total height above the ground, as quoted
            prism(mb(mat), sq, z0, top)
            if p.get("cap"):
                pyramid(mb(p.get("cap_material", "roof")), sq, top, p["cap"])
        elif t in ("dome", "rotunda"):
            r = p["radius"]
            z1 = z0 + p.get("drum", 0.0)
            if p.get("drum"):
                prism(mb(p.get("drum_material", "stone")), circle(px, py, r * (1.0 if t == "rotunda" else 0.92)), z0, z1)
            dome(mb(mat), px, py, r, z1, height=p.get("dome_height", r if t == "dome" else 0.6 * r))
            if p.get("lantern"):
                top = z1 + p.get("dome_height", r if t == "dome" else 0.6 * r)
                lr = max(0.8, r * 0.15)
                prism(mb(p.get("drum_material", "stone")), circle(px, py, lr, 12), top - 0.5, top + p["lantern"] * 0.6)
                dome(mb(mat), px, py, lr * 1.1, top + p["lantern"] * 0.6, height=p["lantern"] * 0.4, n_lon=12, n_lat=4)
        elif t == "fountain":
            r = p.get("radius", 8.0)
            basin = circle(px, py, r).difference(circle(px, py, r - 0.5))
            prism(mb(mat), basin, z0, z0 + p.get("rim", 0.9) + SINK)
            cap(mb("water"), circle(px, py, r - 0.5), z0 + SINK + 0.6)
            # octagonal pedestal, four statue groups (the horses) at its corners and a tapering
            # obelisk in the middle: the silhouette of Luceros' Font dels Estels
            zb = z0 + SINK
            prism(mb(mat), circle(px, py, 3.2, 8), z0, zb + 2.2)
            for k in range(4):
                a_ = math.radians(45 + 90 * k)
                sq = _square(px + 2.3 * math.cos(a_), py + 2.3 * math.sin(a_), 1.6, a_)
                prism(mb(mat), sq, zb + 2.2, zb + 4.6)
            h = p.get("column", 12.0)
            obelisk(mb(mat), px, py, 1.7, 0.7, zb + 2.2, zb + 2.2 + h)
            pyramid(mb(mat), _square(px, py, 0.7, 0.0), zb + 2.2 + h, 1.0)
        else:
            raise ValueError("unknown part type %s in %s" % (t, recipe["id"]))
    return mbs, replaces


PHOTO_OFFSET = 0.08          # m outside the wall, so the photo never z-fights with the building
PHOTO_TEXTURE_DIR = "/Game/Carla/Static/Building/Twins/Shared"


def facade_photo(mb, spec, model, frame, footprints):
    """The photo quad of a ``facade_photos`` entry; returns False when its building is not in this map."""
    fp = footprints.get(int(spec["osm_way"]))
    if fp is None:
        return False
    a = np.array(frame.to_local(*spec["from"]), dtype=float)
    b = np.array(frame.to_local(*spec["to"]), dtype=float)
    ring = fp.exterior
    a = np.array(ring.interpolate(ring.project(Point(*a))).coords[0])[:2]
    b = np.array(ring.interpolate(ring.project(Point(*b))).coords[0])[:2]
    d = b - a
    L = float(np.hypot(*d))
    if L < 1.0:
        raise ValueError("facade photo %s: from/to too close on the outline" % spec["id"])
    n = np.array([d[1], -d[0]]) / L                        # right of from->to
    mid = (a + b) / 2
    u_a, u_b = 0.0, 1.0
    if fp.contains(Point(*(mid + n * 0.5))):
        # the building is on the right: walk the edge the other way so the outside is on the right (the
        # quad's front face), keeping u = 0 at ``from``
        a, b, u_a, u_b, n = b, a, 1.0, 0.0, -n
    a2, b2 = a + n * PHOTO_OFFSET, b + n * PHOTO_OFFSET
    zs = np.asarray(model.sample_z(np.array([a[0], b[0], mid[0]]), np.array([a[1], b[1], mid[1]])), dtype=float)
    z_floor = float(zs.min())
    z0 = z_floor - SINK
    z1 = z_floor + float(spec["height"])
    # v runs DOWN the image (glTF / UE: v = 0 is the top row): the first in-game check (12/9) showed the
    # facade upside down with v up. The sunk strip below the ground repeats the bottom row.
    v_top, v_bot = 0.0, 1.0 + SINK / float(spec["height"])
    normal = np.array([n[0], n[1], 0.0])
    # counter-clockwise seen from outside (the side the normal points to)
    _quad(mb, (a2[0], a2[1], z0), (b2[0], b2[1], z0), (b2[0], b2[1], z1), (a2[0], a2[1], z1), normal,
          [[u_a, v_bot], [u_b, v_bot], [u_b, v_top], [u_a, v_top]])
    return True


def footprints_by_osm(model):
    out = {}
    for b in model.buildings:
        if b.osm_id is not None and b.footprint is not None and not b.footprint.is_empty:
            g = b.footprint
            if g.geom_type == "MultiPolygon":
                g = max(g.geoms, key=lambda q: q.area)
            out[int(b.osm_id)] = g
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--recipes", default=None, help="default: <project>/authoring/landmarks.json")
    ap.add_argument("--out", default=None, help="default: <project>/build/landmarks")
    a = ap.parse_args(argv)
    project = Path(a.project)
    spec = json.loads((project / "project.json").read_text(encoding="utf-8"))
    name = spec["name"]
    model = TwinModel.load(project / "build" / "model" / f"{name}.twin")
    frame = LocalFrame(model.origin_lat, model.origin_lon)
    recipes = json.loads(Path(a.recipes or project / "authoring" / "landmarks.json").read_text(encoding="utf-8"))
    out = Path(a.out) if a.out else project / "build" / "landmarks"
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    fps = footprints_by_osm(model)
    assets, replaced, skipped = [], [], []
    extra_materials = {}
    textures = []
    # OSM Simple 3D Buildings first: every outline building whose parts are mapped gets them
    # (the real domes, towers and roofs); recipes only fill in what OSM has no parts for
    s3db_ids = set()
    parts_path = project / "sources" / "building_parts.json"
    if recipes.get("s3db", True):
        import s3db
        if not parts_path.exists():
            parts_path.write_text(json.dumps(s3db.fetch_parts(spec["source"]["bbox"])), encoding="utf-8")
        raw = json.loads(parts_path.read_text(encoding="utf-8"))
        overrides = {int(k): v for k, v in recipes.get("part_overrides", {}).items() if not k.startswith("_")}
        for e in raw.get("elements", []):
            if e.get("type") == "way" and e["id"] in overrides:
                e.setdefault("tags", {}).update({k: str(v) for k, v in overrides[e["id"]].items()})
        per_bld, n_parts = s3db.build_parts(raw, frame, model)
        s3db_ids = set(per_bld)
        tiles = {}
        for oid, meshes in per_bld.items():
            c = fps[oid].centroid if oid in fps else None
            tile = (int(math.floor(c.x / 250.0)), int(math.floor(c.y / 250.0))) if c is not None else (0, 0)
            for mat, mesh in meshes.items():
                mesh.into(tiles.setdefault((mat, tile), MeshBuilder()))
        for (mat, tile), b in sorted(tiles.items()):
            if b.n_faces == 0:
                continue
            pos, nrm, uv, faces = b.arrays()
            asset = f"{name}_S3D_{mat.replace('s3db_', '')}_{tile[0]}_{tile[1]}".replace("-", "m")
            bbox = write_glb(out / "meshes" / f"{asset}.glb", asset, pos, nrm, uv, faces, mat, (0.7, 0.65, 0.55))
            assets.append({"file": f"meshes/{asset}.glb", "asset": asset, "kind": "landmark", "material": mat,
                           "semantic": "Building", "landmark": "s3db", "triangles": int(len(faces)), "bbox_ue": bbox})
        replaced += sorted(s3db_ids)
        extra_materials.update(s3db.materials())
        for f, dest in s3db.make_window_textures(out / "meshes"):
            textures.append({"file": "meshes/" + f, "dest": dest})
        print(f"OSM 3D buildings: {n_parts} parts on {len(s3db_ids)} buildings")
    for rec in recipes["landmarks"]:
        if rec.get("osm_way") is not None and int(rec["osm_way"]) in s3db_ids and not rec.get("force"):
            continue  # OSM has its parts: they are better than the hand-made silhouette
        res = build(rec, model, frame, fps)
        if res is None:
            skipped.append(rec["id"])
            continue
        mbs, rep = res
        replaced += rep
        for mat, b in mbs.items():
            pos, nrm, uv, faces = b.arrays()
            asset = f"{name}_LM_{rec['id']}_{mat}"
            bbox = write_glb(out / "meshes" / f"{asset}.glb", asset, pos, nrm, uv, faces, mat, COLORS.get(mat, (0.6, 0.6, 0.6)))
            assets.append({"file": f"meshes/{asset}.glb", "asset": asset, "kind": "landmark", "material": "landmark_" + mat,
                           "semantic": SEMANTIC.get(mat, "Building"), "landmark": rec["id"], "triangles": int(len(faces)),
                           "bbox_ue": bbox})
    # photo facades: one material and texture each (the photo covers the whole quad)
    recipe_dir = Path(a.recipes).parent if a.recipes else project / "authoring"
    credits = []
    for spec in recipes.get("facade_photos", []):
        src = recipe_dir / spec["texture"]
        if not src.exists():
            print(f"facade photo {spec['id']}: texture {src} missing, skipped")
            skipped.append("photo:" + spec["id"])
            continue
        b = MeshBuilder()
        if not facade_photo(b, spec, model, frame, fps):
            skipped.append("photo:" + spec["id"])
            continue
        key = f"photo_{spec['id']}"
        tex_name = f"T_Facade_{name}_{spec['id']}"
        (out / "meshes" / (tex_name + src.suffix)).write_bytes(src.read_bytes())
        textures.append({"file": f"meshes/{tex_name}{src.suffix}", "dest": f"{PHOTO_TEXTURE_DIR}/{tex_name}"})
        # MI_Dirt (M_GeneralMaster) brightens 1.2x and adds a dirt normal map and puddles: the first in-game check
        # (12/9) showed the photo washed out; the photo's own colours and flat relief instead
        extra_materials[key] = {"parent": "Ground/MI_Dirt", "texture_path": f"{PHOTO_TEXTURE_DIR}/{tex_name}",
                                "uv": True, "scale": [1.0, 1.0], "tint_intensity": 0.0,
                                "scalars": {"Brightness": 1.0, "Contrast": 1.0, "Saturation": 1.0},
                                "switches": {"Normal On/Off": False, "Puddles On/Off": False}}
        pos, nrm, uv, faces = b.arrays()
        asset = f"{name}_LM_photo_{spec['id']}"
        bbox = write_glb(out / "meshes" / f"{asset}.glb", asset, pos, nrm, uv, faces, key, (0.8, 0.75, 0.65))
        assets.append({"file": f"meshes/{asset}.glb", "asset": asset, "kind": "landmark", "material": key,
                       "semantic": "Building", "landmark": "photo:" + spec["id"], "triangles": int(len(faces)),
                       "bbox_ue": bbox})
        credits.append({"id": spec["id"], "credit": spec.get("credit", "")})
    manifest = {"schema": "twinmodel-landmarks/1", "name": name, "assets": assets, "materials": extra_materials, "textures": textures,
                "photo_credits": credits,
                "replace_buildings": sorted(set(replaced)), "skipped": skipped}
    (out / "landmarks.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{len(recipes['landmarks']) - len(skipped)} landmarks, {len(assets)} meshes, "
          f"replacing {len(set(replaced))} buildings; not in this map: {skipped} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
