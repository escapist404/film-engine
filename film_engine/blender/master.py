"""Run inside Blender. Renders any scene slice from pipeline.json at arbitrary resolution and fps."""
import argparse
import importlib
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy

ENGINE_BLENDER_DIR = Path(__file__).resolve().parent
ENGINE_ROOT = ENGINE_BLENDER_DIR.parents[1]
for p in (str(ENGINE_ROOT), str(ENGINE_BLENDER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
from film_engine.blender.scene_clock import scene_clock
from film_engine.blender.exposure import Exposure
from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, resolve_events, shot_windows


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--act", required=True, help="Scene index (0-based) or scene ID")
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--fps", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preview-frames", type=int, nargs="+")
    parser.add_argument("--audit-only", "--audit_only", action="store_true")
    return parser.parse_args(argv)


def resolve_scene(pipeline: dict, selector: str) -> dict:
    scenes = pipeline["scenes"]
    if selector.isdigit():
        idx = int(selector)
        if 0 <= idx < len(scenes):
            return scenes[idx]
    for scene in scenes:
        if scene["id"] == selector:
            return scene
    raise ValueError(f"Unknown scene selector '{selector}' in {pipeline}")


def main() -> None:
    args = parse_args()
    cfg_path = args.config.resolve() if args.config else None
    pipeline = load_pipeline(cfg_path)
    os.environ["FILM_CONFIG"] = str(pipeline["config_path"])
    os.environ["TEASER_CONFIG"] = str(pipeline["config_path"])
    scenes_dir = pipeline["paths"].get("blender_dir", pipeline["root"] / "scenes" / "blender")
    for p in (str(scenes_dir), str(pipeline["root"])):
        if p not in sys.path:
            sys.path.insert(0, p)
    base_fps = pipeline["base_fps"]

    scene_cfg = resolve_scene(pipeline, str(args.act))
    clock = scene_clock(scene_cfg["id"], pipeline["config_path"])
    blender_cfg = scene_cfg["blender"]
    rate = args.fps / base_fps
    folder = args.out_dir
    folder.mkdir(parents=True, exist_ok=True)

    mod = importlib.import_module(blender_cfg["module"])
    mod.args = SimpleNamespace(
        frame_start=math.floor(clock.source(args.first / rate)),
        audit_only=args.audit_only,
        preview_frames=args.preview_frames,
    )
    entry = getattr(mod, blender_cfg.get("entry", "build"))
    pos_args = [str(folder)] if blender_cfg.get("pass_out_dir") else []
    pos_args.append(args.samples)
    pos_args.extend(blender_cfg.get("extra_args", []))
    kw_args = dict(blender_cfg.get("kwargs", {}))
    if blender_cfg.get("pass_frame_end"):
        kw_args["frame_end"] = clock.source(args.last / rate)

    result = entry(*pos_args, **kw_args)
    if isinstance(result, tuple):
        scene, evaluate = result
    else:
        scene = result

        def evaluate(t: float) -> None:
            scene.frame_set(int(t), subframe=t % 1)

    hooks = blender_cfg.get("post_build") or []
    if isinstance(hooks, dict):
        hooks = [hooks]
    for hook in hooks:
        hook_mod = importlib.import_module(hook["module"])
        getattr(hook_mod, hook.get("entry", "apply"))(scene, **hook.get("kwargs", {}))
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = args.width, args.height, 100
    r.image_settings.file_format = "PNG"
    r.image_settings.compression = 12
    r.use_persistent_data = True
    rig = None
    if scene_cfg["shots"]:
        import json
        from film_engine.blender.shot_camera import ShotCamera
        timing = json.loads(pipeline["paths"]["timeline"].read_text(encoding="utf-8"))
        windows = shot_windows(scene_cfg, resolve_events(pipeline, timing), base_fps)
        rig = ShotCamera(scene, windows, base_fps)

    exposure = Exposure(scene, clock, rate, isinstance(result, tuple) or rig is not None,
                        getattr(evaluate, "deforming", ()))

    def pose(i):
        evaluate(clock.source(i / rate))
        local = i / rate - scene_cfg["lead_in_frames"]
        if rig is not None:
            rig.apply(local)
        bpy.context.view_layer.update()

    def sample(i):
        pose(i)
        exposure.configure(i)
        if args.audit_only:
            exposure.audit(i, pose)
            if rig is not None:
                rig.audit(i / rate - scene_cfg["lead_in_frames"])

    if args.audit_only:
        capture = None
        if pipeline["audit"].get("motion_capture"):
            from film_engine.blender.capture_motion import MotionCapture
            capture = MotionCapture(scene, clock)
        last = None
        for i in range(args.first, args.last + 1):
            t = clock.source(i / rate)
            assert math.isfinite(t) and (last is None or t > last), (i, t, last)
            last = t
            sample(i)
            if capture is not None:
                capture.sample(i / rate)
            assert scene.camera is not None and scene.camera.data.lens > 0
            assert all(math.isfinite(v) for row in scene.camera.matrix_world for v in row)
        if capture is not None:
            capture.write(folder)
        print("SAMPLE AUDIT PASS", scene_cfg["id"], args.first, args.last, clock.knots, flush=True)
        return
    for i in args.preview_frames or range(args.first, args.last + 1):
        if not args.first <= i <= args.last:
            raise ValueError(f"Invalid sample: {i}")
        target = folder / f"{i:05}.png"
        if target.exists():
            continue
        sample(i)
        temp = folder / f".{i:05}.png"
        exposure.render(i, pose, temp)
        temp.replace(target)


if __name__ == "__main__":
    main()
