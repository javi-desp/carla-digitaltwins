"""Place the landmark meshes tools/landmarks.py wrote into a baked twin level, replacing the
procedural buildings on those footprints (``Bldg_<osm id>`` and ``Roof_<osm id>``), and save.

Run inside the editor (commandlet):
    UnrealEditor-Cmd CarlaUnreal.uproject -run=pythonscript -nullrhi -unattended -nosound
      "-script=C:/.../ue/place_landmarks.py --name Alicante --landmarks C:/.../build/landmarks/landmarks.json"

Re-runnable: previously placed landmarks (labels LM_*) are removed first.
"""
import argparse
import json
import os
import sys
import time
import traceback

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_level import (MAP_ROOT, MESH_ROOT, log, warn, spawn, save_all, import_meshes,  # noqa: E402
                        make_material_instances, finish_mesh, asset_key, _always_loaded, load_asset)

NO_NANITE = ("landmark_water",)  # animated water material (world position offset)


def import_textures(manifest):
    """PNG textures the manifest ships (the window bay), imported as Texture2D assets."""
    base = os.path.dirname(manifest["_path"])
    tasks = []
    for t in manifest.get("textures", []):
        dest, asset = t["dest"].rsplit("/", 1)
        task = unreal.AssetImportTask()
        task.set_editor_property("filename", os.path.join(base, t["file"]))
        task.set_editor_property("destination_path", dest)
        task.set_editor_property("destination_name", asset)
        task.set_editor_property("automated", True)
        task.set_editor_property("replace_existing", True)
        task.set_editor_property("save", True)
        tasks.append(task)
    if tasks:
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks(tasks)
        log("imported %d landmark textures" % len(tasks))


def tinted_materials(name, defs, mat_dir):
    """MI_<Name>_<key> for the landmark manifest's tinted materials (OSM colours bucketed into a
    palette): a CARLA parent, an optional base-colour texture, and M_GeneralMaster's tint."""
    import twin_materials
    from bake_level import chain_scalar
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    unreal.EditorAssetLibrary.make_directory(mat_dir)
    out = {}
    for key, d in sorted(defs.items()):
        parent = load_asset(twin_materials._p(d["parent"]))
        if parent is None:
            warn("landmark material %s: parent %s missing" % (key, d["parent"]))
            continue
        mi_name = "MI_%s_%s" % (name, key)
        mi_path = "%s/%s" % (mat_dir, mi_name)
        mic = load_asset(mi_path) if unreal.EditorAssetLibrary.does_asset_exist(mi_path) else             tools.create_asset(mi_name, mat_dir, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
        unreal.MaterialEditingLibrary.set_material_instance_parent(mic, parent)
        scal = {"Tint Intensity": float(d.get("tint_intensity", 0.0))}
        # any other M_GeneralMaster scalar (SimDrive: a photo facade needs Brightness 1, not MI_Dirt's 1.2)
        for pn, val in (d.get("scalars") or {}).items():
            scal[pn] = float(val)
        if d.get("scale"):
            scal["Scale X"], scal["Scale Y"] = float(d["scale"][0]), float(d["scale"][1])
        elif d.get("texture"):
            # the texture replaces the parent's: tile it per metre on the metric UVs
            for pn in ("Scale X", "Scale Y"):
                v = chain_scalar(parent, pn)
                scal[pn] = (v if v and v >= 0.5 else (v or 0.005) * twin_materials.METRIC_UV_FACTOR)
        entries = []
        for pn, val in sorted(scal.items()):
            e = unreal.ScalarParameterValue()
            e.set_editor_property("parameter_info", unreal.MaterialParameterInfo(name=pn))
            e.set_editor_property("parameter_value", val)
            entries.append(e)
        mic.set_editor_property("scalar_parameter_values", entries)
        if d.get("tint"):
            v = unreal.VectorParameterValue()
            v.set_editor_property("parameter_info", unreal.MaterialParameterInfo(name="Tint Color"))
            v.set_editor_property("parameter_value", unreal.LinearColor(*d["tint"], 1.0))
            mic.set_editor_property("vector_parameter_values", [v])
        if d.get("texture") or d.get("texture_path"):
            tp = d.get("texture_path")
            tex = load_asset("%s.%s" % (tp, tp.rsplit("/", 1)[1]) if tp else twin_materials._p(d["texture"]))
            if tex is not None:
                t = unreal.TextureParameterValue()
                t.set_editor_property("parameter_info", unreal.MaterialParameterInfo(name="BaseColor"))
                t.set_editor_property("parameter_value", tex)
                mic.set_editor_property("texture_parameter_values", [t])
        # static switches the material asks for (SimDrive: a photo facade turns off the parent's dirt normal map and
        # puddles, which put relief and wet patches on the photo)
        for sw, on in (d.get("switches") or {}).items():
            try:
                unreal.MaterialEditingLibrary.set_material_instance_static_switch_parameter_value(mic, sw, bool(on))
            except Exception as exc:
                warn("%s: static switch %s: %s" % (mi_name, sw, exc))
        if d.get("uv"):
            for sw in ("World Position", "Triplanar"):
                try:
                    unreal.MaterialEditingLibrary.set_material_instance_static_switch_parameter_value(mic, sw, False)
                except Exception as exc:
                    warn("%s: static switch %s: %s" % (mi_name, sw, exc))
        unreal.MaterialEditingLibrary.update_material_instance(mic)
        unreal.EditorAssetLibrary.save_asset(mi_path, only_if_is_dirty=False)
        out[key] = [mic]
    log("%d tinted landmark materials" % len(out))
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--landmarks", required=True, help="landmarks.json from tools/landmarks.py")
    ap.add_argument("--map-root", default=MAP_ROOT)
    ap.add_argument("--mesh-root", default=MESH_ROOT)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    manifest = json.load(open(args.landmarks, encoding="utf-8"))
    manifest["_path"] = os.path.abspath(args.landmarks)
    name = args.name
    map_dir = "%s/%s" % (args.map_root, name)
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if not les.load_level("%s/%s" % (map_dir, name)):
        raise RuntimeError("cannot load level " + name)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()

    replace = {int(i) for i in manifest.get("replace_buildings", [])}
    doomed = {"Bldg_%d" % i for i in replace} | {"Roof_%d" % i for i in replace}
    # World Partition lists only loaded actors: load the old landmarks and the buildings to
    # replace from their descriptors first (buildings are always loaded, but be safe)
    wpl = unreal.WorldPartitionBlueprintLibrary
    guids = [d.guid for d in wpl.get_actor_descs()
             if str(d.label).startswith("LM_") or str(d.label) in doomed]
    if guids:
        wpl.load_actors(guids)
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    removed_lm, removed_bldg = 0, 0
    for a in sub.get_all_level_actors():
        lab = a.get_actor_label()
        if lab.startswith("LM_"):
            a.destroy_actor()
            removed_lm += 1
        elif lab in doomed:
            a.destroy_actor()
            removed_bldg += 1
    log("removed %d previous landmark actors and %d procedural building actors" % (removed_lm, removed_bldg))

    import_textures(manifest)
    dyn = manifest.get("materials", {})
    mats = make_material_instances(name, {asset_key(a) for a in manifest["assets"] if asset_key(a) not in dyn},
                                   "%s/Materials" % map_dir)
    mats.update(tinted_materials(name, dyn, "%s/Materials" % map_dir))
    mesh_paths = import_meshes(manifest, args.mesh_root, name)
    placed, failed = 0, []
    for a in manifest["assets"]:
        path = mesh_paths.get(a["asset"])
        if path is None:
            failed.append(a["asset"])
            continue
        mesh = load_asset(path)
        key = asset_key(a)
        mic = (mats.get(key) or mats.get("landmark_stone") or [None])[0]
        finish_mesh(mesh, mic, a["kind"], nanite=key not in NO_NANITE)
        unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
        actor = spawn(world, unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0),
                      "LM_" + a["asset"], "Twin/Landmarks")
        if actor is None:
            failed.append(a["asset"])
            continue
        smc = actor.get_editor_property("static_mesh_component")
        smc.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
        if not smc.set_static_mesh(mesh):
            smc.set_editor_property("static_mesh", mesh)
        _always_loaded(actor)  # monuments are seen from afar, like the procedural buildings
        placed += 1
    ok = save_all()
    log("placed %d landmark meshes (%d failed), replaced %d buildings, saved=%s, %.0f s"
        % (placed, len(failed), removed_bldg, ok, time.time() - t0))
    if args.report:
        with open(args.report, "w") as f:
            json.dump({"level_saved": bool(ok), "placed": placed, "failed": failed,
                       "buildings_removed": removed_bldg, "seconds": round(time.time() - t0, 1)}, f, indent=1)
    return 0 if ok and not failed else 1


if __name__ == "__main__":
    try:
        rc = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        unreal.log_error("[place_landmarks] FAILED\n" + traceback.format_exc())
        rc = 1
    print("[place_landmarks] exit %d" % rc, flush=True)
