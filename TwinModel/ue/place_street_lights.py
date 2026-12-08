"""Spawn CARLA's street light (BP_StreetLight) at the positions tools/street_lights.py wrote, in a
baked twin level, and save it. CARLA's light manager picks these lights up and switches them with
the time of day (world.get_lightmanager()), so night drives get lit streets.

Run inside the editor (commandlet):
    UnrealEditor-Cmd CarlaUnreal.uproject -run=pythonscript -nullrhi -unattended -nosound
      "-script=C:/.../ue/place_street_lights.py --name Alicante --lights C:/.../street_lights.json"

Previously placed lamps (labels SL_*) are removed first, so the step can be re-run.
"""
import argparse
import json
import os
import sys
import time
import traceback

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake_level import MAP_ROOT, log, warn, spawn, save_all  # noqa: E402

LIGHT_BP = "/Game/Carla/Blueprints/LevelDesign/BP_StreetLight.BP_StreetLight_C"


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="baked level name under /Game/Carla/Maps/Twins")
    ap.add_argument("--lights", required=True, help="JSON from tools/street_lights.py (CARLA m, deg)")
    ap.add_argument("--yaw-offset", type=float, default=0.0,
                    help="added to each yaw. BP_StreetLight's arm points along its +X (head 3.3 m "
                         "out, 7.4 m up), so the layout's 'facing the road' yaw puts the head over "
                         "the carriageway (checked in game, top-down at night)")
    ap.add_argument("--limit", type=int, default=0, help="place only the first N (tests)")
    ap.add_argument("--lumens", type=float, default=25000.0,
                    help="lamp output (LED road luminaire: 10-25 klm; 15 klm looked too dark in the "
                         "driver's view with CARLA's auto exposure)")
    ap.add_argument("--radius-m", type=float, default=35.0,
                    help="light attenuation radius; CARLA widens it to 70 m at runtime unless "
                         "carla.Light.MinAttenuationRadius is lowered")
    ap.add_argument("--map-root", default=MAP_ROOT)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    t0 = time.time()
    lamps = json.load(open(args.lights, encoding="utf-8"))
    if args.limit:
        lamps = lamps[:args.limit]

    map_path = "%s/%s/%s" % (args.map_root, args.name, args.name)
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    if not les.load_level(map_path):
        raise RuntimeError("cannot load level " + map_path)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    log("level %s loaded, %d street lights to place" % (world.get_name(), len(lamps)))

    # World Partition: only loaded actors are listed, so first load every previously placed lamp
    # (from the actor descriptors, which cover unloaded cells too), or a re-run duplicates them
    try:
        wpl = unreal.WorldPartitionBlueprintLibrary
        guids = [d.guid for d in wpl.get_actor_descs() if str(d.label).startswith("SL_")]
        if guids:
            wpl.load_actors(guids)
            log("loaded %d previously placed street lights from unloaded cells" % len(guids))
    except Exception as exc:
        warn("could not load previous street lights through World Partition: %s" % exc)
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    stale = [a for a in sub.get_all_level_actors() if a.get_actor_label().startswith("SL_")]
    for a in stale:
        a.destroy_actor()
    if stale:
        log("removed %d previously placed street lights" % len(stale))

    cls = unreal.EditorAssetLibrary.load_blueprint_class(LIGHT_BP.rsplit(".", 1)[0])
    if cls is None:
        raise RuntimeError("cannot load " + LIGHT_BP)
    placed, failed = 0, []
    for l in lamps:
        loc = unreal.Vector(l["x"] * 100.0, l["y"] * 100.0, l["z"] * 100.0)
        rot = unreal.Rotator(roll=0.0, pitch=0.0, yaw=l["yaw"] + args.yaw_offset)
        actor = spawn(world, cls, loc, rot, label=l["id"], folder="StreetLights")
        if actor is None:
            failed.append(l["id"])
            continue
        placed += 1
        # A freshly spawned BP_StreetLight carries intensity 0 and a hidden spot light (CARLA's own
        # towns set them per placed lamp). Author the lamp as lit: CarlaLight intensity in lumens
        # (LED road luminaire, ~15 klm) and a warm colour; the light manager still switches it
        # with day/night.
        for comp in actor.get_components_by_class(unreal.ActorComponent):
            try:
                if isinstance(comp, unreal.LocalLightComponent):
                    comp.set_editor_property("intensity_units", unreal.LightUnits.LUMENS)
                    comp.set_editor_property("intensity", args.lumens)
                    comp.set_editor_property("light_color", unreal.Color(r=255, g=209, b=163, a=255))
                    comp.set_editor_property("attenuation_radius", args.radius_m * 100.0)
                    comp.set_editor_property("visible", True)
                elif comp.get_class().get_name() in ("BP_Lights_C", "CarlaLight"):
                    comp.set_editor_property("light_intensity", args.lumens)
                    comp.set_editor_property("light_color", unreal.LinearColor(1.0, 0.82, 0.64, 1.0))
            except Exception as exc:
                warn("%s: %s on %s" % (l["id"], exc, comp.get_name()))
    ok = save_all()
    log("placed %d / %d street lights, %d failed, saved=%s, %.0f s"
        % (placed, len(lamps), len(failed), ok, time.time() - t0))
    if failed:
        warn("failed: %s" % ", ".join(failed[:20]))
    if args.report:
        with open(args.report, "w") as f:
            json.dump({"level_saved": bool(ok), "placed": placed, "requested": len(lamps),
                       "failed": failed, "lumens": args.lumens,
                       "seconds": round(time.time() - t0, 1)}, f, indent=1)
    return 0 if (placed or not lamps) and ok else 1


if __name__ == "__main__":
    try:
        rc = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        unreal.log_error("[place_street_lights] FAILED\n" + traceback.format_exc())
        rc = 1
    print("[place_street_lights] exit %d" % rc, flush=True)
