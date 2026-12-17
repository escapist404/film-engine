"""Manifest-driven resolution, timeline, dependency, and path resolution."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path

DEFAULT_CONFIG: Path | None = None


def find_project_config(start: Path | None = None) -> Path:
    """Locate spec/pipeline.json or pipeline.json from env or upward from start/CWD."""
    for var in ("FILM_CONFIG", "TEASER_CONFIG"):
        raw = os.environ.get(var)
        if raw:
            return Path(raw).resolve()
    base = (start or Path.cwd()).resolve()
    for directory in (base, *base.parents[:5]):
        for rel in ("spec/pipeline.json", "pipeline.json"):
            candidate = directory / rel
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(
        "Could not locate spec/pipeline.json or pipeline.json; pass --config or set FILM_CONFIG."
    )


def motion_profiles_env(pipeline: dict) -> str:
    """Return the environment variable name overriding motion_profiles for this project."""
    return pipeline.get("audit", {}).get("motion_profiles_env", "MOTION_PROFILES_PATH")


def checked_motion_profiles(pipeline: dict) -> Path | None:
    """Check the actual input used by Blender before starting or archiving a take."""
    path = pipeline["paths"].get("motion_profiles")
    expected = pipeline["audit"].get("motion_profiles_sha256")
    if path is None and not expected:
        return None
    if path is None or not expected:
        raise ValueError("Set both paths.motion_profiles and audit.motion_profiles_sha256")
    actual = Path(os.environ.get(motion_profiles_env(pipeline), path)).resolve()
    if not actual.is_file() or hashlib.sha256(actual.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Missing or mismatched robot motion profiles in {actual}")
    return actual


def _resolve_path(base: Path, raw: str) -> Path:
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (base / p).resolve()


def resolve_value(val, root: Path) -> int | None:
    """Resolve either an integer literal or a {file, key} reference relative to root."""
    if val is None:
        return None
    if isinstance(val, dict):
        data = json.loads((root / val["file"]).read_text(encoding="utf-8"))
        return int(data[val["key"]])
    return int(val)


def load_pipeline(config_path: Path | None = None, *, root: Path | None = None) -> dict:
    """Load pipeline.json and merge scene timings from narration.json."""
    if config_path is not None:
        cfg_file = Path(config_path).resolve()
        proj_root = None
    elif root is not None:
        proj_root = Path(root).resolve()
        spec_cfg = proj_root / "spec" / "pipeline.json"
        cfg_file = spec_cfg if spec_cfg.is_file() else (proj_root / "pipeline.json")
    else:
        cfg_file = find_project_config()
        proj_root = None

    raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    project = raw["project"]
    if proj_root is None:
        proj_root = (cfg_file.parent / project.get("root", ".")).resolve()
    canvas = project["canvas"]
    defaults = project.get("defaults", {})
    raw_paths = raw["paths"]
    paths = {k: _resolve_path(proj_root, v) for k, v in raw_paths.items()}
    edit = json.loads(paths["edit"].read_text(encoding="utf-8")) if "edit" in paths else {}
    cameras = json.loads(paths["cameras"].read_text(encoding="utf-8")) if "cameras" in paths else {}
    contacts = json.loads(paths["contacts"].read_text(encoding="utf-8")) if "contacts" in paths else {}

    script = json.loads(paths["narration"].read_text(encoding="utf-8"))
    narration_scenes = script["scenes"]
    manifest_scenes = raw["scenes"]
    if set(edit.get("scenes", {})) - {s["id"] for s in manifest_scenes}:
        raise ValueError("Unknown scene ID in edit definition")
    if (set(cameras) | set(contacts)) - {s["id"] for s in manifest_scenes}:
        raise ValueError("Unknown camera or contact scene")
    if len(manifest_scenes) != len(narration_scenes):
        raise ValueError(
            f"Scene count mismatch between {cfg_file.name} ({len(manifest_scenes)}) "
            f"and {paths['narration'].name} ({len(narration_scenes)})"
        )

    default_overlap = int(raw.get("transitions", {}).get("default_overlap_frames", 0))
    last_idx = len(manifest_scenes) - 1
    merged_scenes: list[dict] = []
    for idx, (m_scene, n_scene) in enumerate(zip(manifest_scenes, narration_scenes)):
        if m_scene["id"] != n_scene["id"]:
            raise ValueError(
                f"Scene ID mismatch at index {idx}: {m_scene['id']} != {n_scene['id']}"
            )
        enter_overlap = int(
            m_scene["enter_overlap"]
            if "enter_overlap" in m_scene
            else (default_overlap if idx > 0 else 0)
        )
        exit_overlap = int(
            m_scene["exit_overlap"]
            if "exit_overlap" in m_scene
            else (default_overlap if idx < last_idx else 0)
        )
        cut = edit.get("scenes", {}).get(m_scene["id"], {})
        measured = {}
        for name, stage in contacts.get(m_scene["id"], {}).items():
            item = dict(stage)
            # Derive subsidiary events from the same source pose as their
            # mechanism without introducing a second key on the retiming curve.
            if "source_key" in item:
                ref = item["source_key"]
                source = cut.get("keys", {}).get(ref, cut.get("events", {}).get(ref, {}).get("pose"))
                if source is None or "source_pose" in item:
                    raise ValueError(f"Invalid contact reference {m_scene['id']}.{name}")
                item["source_pose"] = source + item.get("source_offset_sec", 0) * script["fps"]
            measured[name] = item
        merged_scenes.append({
            "index": idx,
            "id": m_scene["id"],
            "component": m_scene["component"],
            "plate": m_scene["plate"],
            "blender": {**defaults.get("blender", {}), **m_scene.get("blender", {})},
            "edit": cut,
            "cut_events": m_scene.get("cut_events", []),
            "shots": cameras.get(m_scene["id"], []),
            "contacts": measured,
            "clip_catalog": m_scene.get("clip_catalog"),
            "start_frame": int(n_scene["start_frame"]),
            "duration_frames": int(n_scene["duration_frames"]),
            "voice_preroll_frames": int(n_scene.get("voice_preroll_frames", 0)),
            "enter_overlap": enter_overlap,
            "exit_overlap": exit_overlap,
            "hold_end": bool(m_scene.get("hold_end", False)),
            "lead_in_frames": int(m_scene.get("lead_in_frames", 0)),
            "bridge_to_next": m_scene.get("bridge_to_next"),
            "plate_end_frames": resolve_value(m_scene.get("plate_end_frames"), proj_root),
            "cues": n_scene.get("cues", []),
        })

    audit_raw = dict(raw.get("audit", {}))
    if "dark_allowed_offset_frames" in audit_raw:
        audit_raw["dark_allowed_offset_frames"] = resolve_value(
            audit_raw["dark_allowed_offset_frames"], proj_root
        )

    return {
        "root": proj_root,
        "config_path": cfg_file,
        "project_name": project["name"],
        "brand": project.get("brand") or project["name"].split("_")[0],
        "composition": project["composition"],
        "audio": raw.get("audio", {}),
        "canvas_w": int(canvas["width"]),
        "canvas_h": int(canvas["height"]),
        "defaults": {
            "width": int(defaults.get("width", canvas["width"])),
            "height": int(defaults.get("height", canvas["height"])),
            "fps": int(defaults.get("fps", script["fps"])),
            "samples": int(defaults.get("samples", 24)),
        },
        "paths": paths,
        "base_fps": int(script["fps"]),
        "total_base_frames": int(script["total_frames"]),
        "default_overlap": default_overlap,
        "transitions": raw.get("transitions", {}),
        "subtitles": raw.get("subtitles", {}),
        "edit": edit,
        "audit": audit_raw,
        "scenes": merged_scenes,
    }


def resolve_events(pipeline: dict, timeline: dict) -> dict:
    """Resolve spoken words and dependent contacts on the narration clock.

    Times in the voice tokens are absolute and half open. A pose is a key in
    the native Blender take, before lead-in or retiming. The same resolved
    event drives the plate, foreground graphic and sample-accurate Foley.
    """
    rate = pipeline["base_fps"]
    edit = pipeline.get("edit", {})
    outro = {}
    result = {}
    for scene in pipeline["scenes"]:
        rules = scene.get("edit", {}).get("events", {})
        prefix = f"a{scene['index']}."
        begin = scene["start_frame"]

        def resolve(name, chain=()):
            event_id = prefix + name
            if event_id in result:
                return result[event_id]["local"]
            if name in chain or name not in rules:
                raise ValueError(f"Unresolvable event {event_id}, references {chain}")
            rule = rules[name]
            if sum(k in rule for k in ("cue", "relative", "between", "outro")) != 1:
                raise ValueError(f"{event_id} must have exactly one time source")
            info = {"sceneId": scene["id"]}
            if "cue" in rule:
                cue = timeline["voice"][rule["cue"]]
                if cue["sceneId"] != scene["id"]:
                    raise ValueError(f"{event_id} points outside {scene['id']}")
                hits = [(i, tok) for i, tok in enumerate(cue["tokens"]) if tok["key"] == rule["word"]]
                nth = int(rule.get("occurrence", 1))
                if not (1 <= nth <= len(hits)) or ("occurrence" not in rule and len(hits) > 1):
                    raise ValueError(f"Missing or ambiguous token in {event_id}: {rule} ({len(hits)} matches)")
                index, token = hits[nth - 1]
                lead = int(rule.get("lead", edit.get("lead_frames", 0)))
                f = token["start_frame"] - begin - lead
                info.update(cue=rule["cue"], token=index, word=token["word"], lead=lead,
                            word_sec=token["start_sec"], word_frame=token["start_frame"])
            elif "relative" in rule:
                dt = float(rule["offset_sec"]) * rate
                f = resolve(rule["relative"], chain + (name,)) + (dt if rule.get("subframe") else round(dt))
                info.update(parent=prefix + rule["relative"])
            elif "between" in rule:
                a, b = (resolve(key, chain + (name,)) for key in rule["between"])
                fraction = float(rule["fraction"])
                if a >= b or not 0 <= fraction <= 1:
                    raise ValueError(f"Invalid interpolation in {event_id}")
                exact = a + fraction * (b - a)
                f = exact if rule.get("subframe") else round(exact)
                info.update(between=[prefix + key for key in rule["between"]])
            else:
                if not outro:
                    outro.update(json.loads(pipeline["paths"]["outro"].read_text(encoding="utf-8")))
                f = int(outro[rule["outro"]])
                info.update(outro=rule["outro"])
            if isinstance(f, float):
                f = round(f, 8)
            if not 0 <= f < scene["duration_frames"]:
                raise ValueError(f"{event_id} falls outside its scene at {f}")
            if "pose" in rule:
                info["pose"] = rule["pose"]
            result[event_id] = dict(**info, frame=begin + f, local=f, sec=(begin + f) / rate)
            return f

        for key in rules:
            resolve(key)
        # These are measured subframe contacts, not additional retiming knots.
        # Solve the edit in reverse so changing a word moves the Foley with the mesh.
        if scene["contacts"]:
            knots = motion_knots(scene, result)
            origin = scene["blender"].get("time_origin", 1)
            for name, contact in scene["contacts"].items():
                event_id = prefix + name
                if event_id in result:
                    raise ValueError(f"Duplicate contact {event_id}")
                f = round(inverse_motion_time(knots, contact["source_pose"] - origin), 8)
                if not 0 <= f < scene["duration_frames"]:
                    raise ValueError(f"Contact outside take {event_id} at {f}")
                result[event_id] = dict(sceneId=scene["id"], frame=begin+f, local=f,
                                        sec=(begin+f)/rate, **contact)
    return result


def shot_windows(scene: dict, events: dict, base_fps: int) -> list[dict]:
    """Resolve alternate cameras to half-open intervals on the local narration clock."""
    stop = scene["duration_frames"] + (0 if scene["hold_end"] else scene["exit_overlap"])
    prefix = f"a{scene['index']}."

    def point(spec):
        event = events[prefix + spec["event"]]
        if event["sceneId"] != scene["id"]:
            raise ValueError(f"Shot event is in a different scene: {event}")
        return round(event["local"] + base_fps * float(spec.get("offset_sec", 0.)), 8)

    out, names = [], set()
    for shot in scene.get("shots", []):
        lo = point(shot["start"]) if shot["start"] is not None else 0
        hi = point(shot["end"]) if shot["end"] is not None else stop
        if not (0 <= lo < hi <= stop) or (out and lo < out[-1]["hi"]):
            raise ValueError(f"Invalid or overlapping shot {shot['id']} in {scene['id']}: {lo}..{hi}")
        if not shot["id"] or shot["id"] in names:
            raise ValueError(f"Duplicate or missing camera ID in {scene['id']}")
        names.add(shot["id"])
        view = dict(shot, lo=lo, hi=hi)
        # A continuous move can have handles outside its close-up interval.
        # Keep the active-view boundaries stable for the acoustic clock.
        if "travel" in shot:
            travel = shot["travel"]
            begin, lock, release, end = (point(travel[k]) for k in ("start", "lock", "release", "end"))
            if not (travel["mode"] in ("zoom", "orbit") and
                    0 <= begin < lo < lock < release <= hi <= end <= stop and release < end):
                raise ValueError(f"Invalid continuous shot {shot['id']} in {scene['id']}")
            view["drive"] = (begin, lock, release, end)
        if out:
            tail = out[-1]["drive"][-1] if "drive" in out[-1] else out[-1]["hi"]
            head = view["drive"][0] if "drive" in view else lo
            if tail > head:
                raise ValueError(f"Overlapping motion handles for {scene['id']}")
        out.append(view)
    return out


def motion_knots(scene: dict, events: dict) -> list:
    """Construct a monotone retime. Leave the archive bridge and handles at 1x."""
    origin = scene["blender"].get("time_origin", 1)
    points = [(event["local"], event["pose"] - origin) for event in events.values()
              if event["sceneId"] == scene["id"] and "pose" in event]
    if not points:
        return []
    last = scene["duration_frames"] - 1
    if scene["bridge_to_next"]:
        last = scene["duration_frames"] - scene["bridge_to_next"]["lead_frames"]
    source_length = scene.get("edit", {}).get("source_duration_frames", scene["duration_frames"])
    end = last + source_length - scene["duration_frames"]
    points = sorted([(0, 0), *points, (last, end)])
    slopes = []
    for (x, y), (xx, yy) in zip(points, points[1:]):
        if x >= xx or y >= yy or x < 0 or xx > last:
            raise ValueError(f"{scene['id']}: crossed motion anchors {(x, y)}, {(xx, yy)}")
        slopes.append((yy - y) / (xx - x))
    # Unit endpoint slopes at joins and on adjacent 1:1 physical segments.
    # The slope limiter prevents any overshoot or backwards evaluation.
    result = []
    for i, (x, y) in enumerate(points):
        a, b = (slopes[i - 1] if i else 1), (slopes[i] if i < len(slopes) else 1)
        d = 1 if a == 1 or b == 1 else 2 * a * b / (a + b)
        result.append((x, y, min(d, 2 * min(a, b))))
    return result


def motion_time(knots: list, frame: float) -> float:
    """Evaluate continuous source motion, in scene-local base ticks, before sampling."""
    if not knots or frame <= knots[0][0]:
        return frame
    if frame >= knots[-1][0]:
        return frame + (knots[-1][1] - knots[-1][0])
    for (a, y, da), (b, z, db) in zip(knots, knots[1:]):
        if frame <= b:
            u = (frame - a) / (b - a)
            v = 1 - u
            return v*v*(1 + 2*u)*y + u*u*(1 + 2*v)*z + (b-a)*u*v*(v*da - u*db)
    raise ValueError(f"Non-finite motion time {frame}")


def inverse_motion_time(knots: list, source: float) -> float:
    """Invert the monotone take curve to better than a PCM sample."""
    if not knots or source <= knots[0][1]:
        return source
    if source >= knots[-1][1]:
        return source + (knots[-1][0] - knots[-1][1])
    lo, hi = knots[0][0], knots[-1][0]
    for _ in range(44):
        mid = (lo + hi) * .5
        if motion_time(knots, mid) < source:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * .5


def load_timeline(root: Path | None = None, config_path: Path | None = None) -> dict:
    """Alias for load_pipeline supporting either config_path or project root."""
    return load_pipeline(config_path=config_path, root=root)


def resolve_dimensions(
    width: int | None = None,
    height: int | None = None,
    *,
    canvas: tuple[int, int] = (1920, 1080),
    defaults: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Resolve even target pixel dimensions, preserving canvas aspect when one side is omitted."""
    cw, ch = canvas
    if width is None and height is None:
        return defaults if defaults is not None else (cw, ch)
    if width is None:
        assert height is not None
        width = max(2, round(height * cw / ch / 2) * 2)
    elif height is None:
        height = max(2, round(width * ch / cw / 2) * 2)
    if width < 64 or height < 64 or width % 2 != 0 or height % 2 != 0:
        raise ValueError(
            f"Target dimensions must be even integers >= 64, got {width}x{height}"
        )
    return int(width), int(height)


def scale_frames(base_frames: int, fps: int, base_fps: int) -> int:
    """Convert a frame count on the base clock to the target fps."""
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}")
    # Match Math.round in Remotion, including half ticks when rates differ.
    return math.floor(base_frames * fps / base_fps + .5)


def total_output_frames(pipeline: dict, fps: int) -> int:
    """Total output frame count for the full timeline at target fps."""
    return scale_frames(pipeline["total_base_frames"], fps, pipeline["base_fps"])


def act_starts(pipeline: dict, fps: int) -> list[int]:
    """Start frame indices for each scene at target fps."""
    base_fps = pipeline["base_fps"]
    return [scale_frames(s["start_frame"], fps, base_fps) for s in pipeline["scenes"]]


def scene_span(scene, fps, base_fps):
    """Round absolute cuts once so successive scenes meet on the same sample."""
    start = scene["start_frame"]
    return (scale_frames(start + scene["duration_frames"], fps, base_fps)
            - scale_frames(start, fps, base_fps))


def act_plate_frames(
    pipeline: dict,
    scene_idx: int,
    fps: int,
    *,
    include_full_duration: bool = False,
) -> int:
    """Required rendered plate frames for a given scene at target fps."""
    scenes = pipeline["scenes"]
    if not 0 <= scene_idx < len(scenes):
        raise ValueError(f"Scene index out of range 0..{len(scenes) - 1}: {scene_idx}")
    scene = scenes[scene_idx]
    base_fps = pipeline["base_fps"]
    dur = scene_span(scene, fps, base_fps)
    if scene["plate_end_frames"] is not None and not include_full_duration:
        return scale_frames(scene["plate_end_frames"], fps, base_fps)
    bridge = scene["bridge_to_next"]
    if bridge:
        return (dur - scale_frames(bridge["lead_frames"], fps, base_fps)
                + scale_frames(bridge["fade_frames"], fps, base_fps))
    if scene["hold_end"]:
        return dur
    return (dur + scale_frames(scene["lead_in_frames"], fps, base_fps)
            + scale_frames(scene["exit_overlap"], fps, base_fps))


def shot_blends(pipeline: dict, fps: int) -> dict:
    """Extra plate dependencies for the opposite side of each camera dissolve."""
    base = pipeline["base_fps"]
    span = pipeline.get("transitions", {}).get("shot_dissolve_seconds", 0.) * fps
    if span <= 1:
        return {}
    events = json.loads(pipeline["paths"]["timeline"].read_text(encoding="utf-8"))["events"]
    edges = {}
    for scene in pipeline["scenes"]:
        marks = set()
        for shot in shot_windows(scene, events, base):
            if "travel" not in shot:
                marks.update((shot["lo"], shot["hi"]))
        for k in scene.get("cut_events", []):
            if events[k]["sceneId"] != scene["id"]:
                raise ValueError(f"Cut outside scene for {k}")
            marks.add(events[k]["local"])
        if not marks:
            continue
        index = scene["index"]
        count = act_plate_frames(pipeline, index, fps)
        lead = scale_frames(scene["lead_in_frames"], fps, base)
        for mark in marks:
            if not 0 < mark < scene["duration_frames"]:
                continue
            cut = math.ceil(mark*fps/base-1e-7) + lead
            if not 0 < cut < count:
                raise ValueError(f"Camera cut outside plate {index} at {cut}")
            for t in range(max(0, cut-math.ceil(span/2)), min(count, cut+math.ceil(span/2))):
                if abs(t+.5-cut) >= span/2:
                    continue
                handle = cut if t < cut else cut-1
                if (index, t) in edges and edges[index, t] != handle:
                    raise ValueError(f"Overlapping camera transitions at {index}:{t}")
                edges[index, t] = handle
    return edges


def frame_dependencies(pipeline: dict, frame_idx: int, fps: int):
    """Yield (scene_idx, plate_frame_idx) needed to composite output frame_idx at target fps."""
    base_fps = pipeline["base_fps"]
    scenes = pipeline["scenes"]
    for i, scene in enumerate(scenes):
        begin = scale_frames(scene["start_frame"], fps, base_fps)
        dur = scene_span(scene, fps, base_fps)
        exit_overlap = scale_frames(scene["exit_overlap"], fps, base_fps)
        t = frame_idx - begin
        if t < 0 or t >= dur + exit_overlap:
            continue

        bridge = scene["bridge_to_next"]
        if bridge:
            bridge_start = dur - scale_frames(int(bridge["lead_frames"]), fps, base_fps)
            bridge_end = bridge_start + scale_frames(int(bridge["fade_frames"]), fps, base_fps)
            if t >= bridge_start:
                yield i + 1, t - bridge_start
            if t >= bridge_end:
                continue

        if scene["plate_end_frames"] is not None:
            end_plate = scale_frames(scene["plate_end_frames"], fps, base_fps)
            if t >= end_plate:
                continue

        if scene["lead_in_frames"]:
            t += scale_frames(scene["lead_in_frames"], fps, base_fps)
        if scene["hold_end"]:
            t = min(t, dur - 1)
        cache = pipeline.setdefault("_blends", {})
        if fps not in cache:
            cache[fps] = shot_blends(pipeline, fps)
        if (i, t) in cache[fps]:
            yield i, cache[fps][i, t]
        yield i, t


def resolve_scene_selector(pipeline: dict, token: str) -> tuple[int, int | None, int | None]:
    """Parse '<idx|id>' or '<idx|id>:first:last' into (scene_idx, first, last)."""
    parts = token.split(":")
    if len(parts) not in (1, 3):
        raise ValueError(f"Invalid scene selector '{token}'; expected '<id|idx>' or '<id|idx>:first:last'")
    head = parts[0]
    if head.isdigit():
        idx = int(head)
    else:
        by_id = {s["id"]: s["index"] for s in pipeline["scenes"]}
        if head not in by_id:
            raise ValueError(f"Unknown scene ID '{head}'")
        idx = by_id[head]
    if not 0 <= idx < len(pipeline["scenes"]):
        raise ValueError(f"Scene index out of range: {idx}")
    if len(parts) == 1:
        return idx, None, None
    return idx, int(parts[1]), int(parts[2])


@dataclass(frozen=True)
class RenderSpec:
    width: int
    height: int
    fps: int
    samples: int
    plate_mode: str
    plate_dir: Path
    plate_rel: str
    frames_dir: Path
    output_path: Path
    tag: str


def default_output_name(
    pipeline: dict,
    width: int,
    height: int,
    fps: int,
) -> str:
    """Standardized output filename derived from project name, resolution, and fps."""
    canvas = (pipeline["canvas_w"], pipeline["canvas_h"])
    std_w, _ = resolve_dimensions(height=height, canvas=canvas)
    label = f"{height}p{fps}" if width == std_w else f"{width}x{height}p{fps}"
    return f"{pipeline['project_name']}_{label}.mp4"


def _resolve_plate_dir(
    public_dir: Path,
    plates_dir: Path,
    renders_dir: Path,
    plate_dir: str | None,
    plate_mode: str,
    tag: str,
) -> tuple[Path, str]:
    if plate_dir:
        candidate = Path(plate_dir)
        resolved = candidate.resolve() if candidate.is_absolute() else (public_dir / candidate).resolve()
    elif plate_mode == "mp4":
        resolved = plates_dir.resolve()
    else:
        resolved = (renders_dir / tag).resolve()
    try:
        rel = resolved.relative_to(public_dir.resolve()).as_posix()
    except ValueError as exc:
        raise ValueError(f"plate_dir must live inside {public_dir}, got {resolved}") from exc
    return resolved, rel


def add_render_args(
    parser: argparse.ArgumentParser,
    *,
    default_plate_mode: str = "png",
) -> None:
    """Register shared manifest, resolution, frame rate, sample, and path flags."""
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to pipeline.json manifest")
    parser.add_argument("--width", type=int, default=None, help="Target width in pixels (defaults to aspect-matched height or manifest default)")
    parser.add_argument("--height", type=int, default=None, help="Target height in pixels (defaults to aspect-matched width or manifest default)")
    parser.add_argument("--fps", type=int, default=None, help="Target frame rate in Hz (default: manifest default)")
    parser.add_argument("--samples", type=int, default=None, help="Renderer samples per frame (default: manifest default)")
    parser.add_argument("--plate-mode", choices=("png", "mp4"), default=default_plate_mode, help="Plate source type for Remotion")
    parser.add_argument("--plate-dir", default=None, help="Plate directory under public_dir (default: renders_dir/<tag> or plates_dir)")
    parser.add_argument("--frames-dir", default=None, help="Temporary composited PNG directory (default: work_dir/<tag>/frames)")
    parser.add_argument("--output", default=None, help="Output MP4 path (default: output_dir/<project_name>_<spec>.mp4)")


def spec_from_args(args: argparse.Namespace) -> tuple[dict, RenderSpec]:
    """Load manifest and construct a validated RenderSpec from parsed CLI arguments."""
    pipeline = load_pipeline(config_path=getattr(args, "config", DEFAULT_CONFIG))
    proj_root = pipeline["root"]
    paths = pipeline["paths"]
    defaults = pipeline["defaults"]
    canvas = (pipeline["canvas_w"], pipeline["canvas_h"])

    width, height = resolve_dimensions(
        getattr(args, "width", None),
        getattr(args, "height", None),
        canvas=canvas,
        defaults=(defaults["width"], defaults["height"]),
    )
    fps = int(args.fps) if getattr(args, "fps", None) is not None else defaults["fps"]
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}")
    samples = int(args.samples) if getattr(args, "samples", None) is not None else defaults["samples"]
    if samples <= 0:
        raise ValueError(f"Samples must be positive, got {samples}")

    plate_mode = args.plate_mode
    tag = f"{width}x{height}p{fps}"
    plate_dir, plate_rel = _resolve_plate_dir(
        paths["public_dir"],
        paths["plates_dir"],
        paths["renders_dir"],
        args.plate_dir,
        plate_mode,
        tag,
    )
    frames_dir = (
        _resolve_path(proj_root, args.frames_dir)
        if args.frames_dir
        else (paths["work_dir"] / tag / "frames")
    )
    output_path = (
        _resolve_path(proj_root, args.output)
        if args.output
        else (paths["output_dir"] / default_output_name(pipeline, width, height, fps))
    )
    spec = RenderSpec(
        width=width,
        height=height,
        fps=fps,
        samples=samples,
        plate_mode=plate_mode,
        plate_dir=plate_dir,
        plate_rel=plate_rel,
        frames_dir=frames_dir,
        output_path=output_path,
        tag=tag,
    )
    return pipeline, spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    args = parser.parse_args()
    pipeline, spec = spec_from_args(args)
    payload = {
        "project_name": pipeline["project_name"],
        "config_path": str(pipeline["config_path"]),
        "width": spec.width,
        "height": spec.height,
        "fps": spec.fps,
        "samples": spec.samples,
        "plate_mode": spec.plate_mode,
        "plate_dir": str(spec.plate_dir),
        "plate_rel": spec.plate_rel,
        "frames_dir": str(spec.frames_dir),
        "output_path": str(spec.output_path),
        "tag": spec.tag,
        "total_frames": total_output_frames(pipeline, spec.fps),
        "act_plate_frames": [
            act_plate_frames(pipeline, i, spec.fps) for i in range(len(pipeline["scenes"]))
        ],
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
