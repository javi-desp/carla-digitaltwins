"""SimDrive: collision of the facade "atoms" (BP_BuildingGen modules) as their real geometry.

The ground-floor shop modules carry an awning ~2 m deep; their simple collision is one box from
the pavement up to the awning, an invisible wall 2 m in front of every facade. In narrow streets
(Arquebisbe Loaces, Alicante) it reached into the lane and the autopilot stuck against it. With
complex-as-simple collision a car only touches the real wall (and passes under the awning).

Shared assets: fixes every baked map at once, no re-bake. Run headless (editor closed):

    UnrealEditor-Cmd.exe CarlaUnreal.uproject -run=pythonscript -script="<this file> [--apply]"

Without --apply it only reports. Writes a JSON report next to this file's log (stdout).
"""
import sys

import unreal

PIECES = "/CarlaDigitalTwinsTool/Static/Building/Buildings/BuildingPieces"  # = bake_level.BGEN_PIECES

def fix(APPLY=True):
    """Report (and with APPLY set) the collision of every facade piece; returns how many changed."""
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    reg.scan_paths_synchronous([PIECES], True)
    meshes = sorted(p.split(".")[0] for p in unreal.EditorAssetLibrary.list_assets(PIECES, recursive=True)
                    if reg.get_asset_by_object_path(p).asset_class_path.asset_name == "StaticMesh")
    unreal.log_warning("SIMDRIVE facade meshes: %d" % len(meshes))

    changed = 0
    for path in meshes:
        mesh = unreal.EditorAssetLibrary.load_asset(path)
        if mesh is None:
            continue
        bs = mesh.get_editor_property("body_setup")
        if bs is None:
            unreal.log_warning("SIMDRIVE  %s: no body setup" % path)
            continue
        flag = bs.get_editor_property("collision_trace_flag")
        agg = bs.get_editor_property("agg_geom")
        nbox = len(agg.get_editor_property("box_elems"))
        nconv = len(agg.get_editor_property("convex_elems"))
        b = mesh.get_bounding_box()
        size = b.max - b.min
        unreal.log_warning("SIMDRIVE  %s flag=%s boxes=%d convex=%d size=(%.0f,%.0f,%.0f)" %
                   (path, flag, nbox, nconv, size.x, size.y, size.z))
        if APPLY and flag != unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE:
            bs.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_COMPLEX_AS_SIMPLE)
            unreal.EditorAssetLibrary.save_loaded_asset(mesh, only_if_is_dirty=False)
            changed += 1
    unreal.log_warning("SIMDRIVE facade collision: %d meshes, %d changed (apply=%s)" % (len(meshes), changed, APPLY))
    return changed


if __name__ == "__main__":
    fix("--apply" in sys.argv)
