#!/usr/bin/env python3
"""Inspect one scene or verify any manifest-configured video project."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import wave

from film_engine.audio.timeline import frames_for_ms, script_hash, subtitles  # noqa: E402
from film_engine.tools.render_spec import DEFAULT_CONFIG, act_plate_frames, checked_motion_profiles, load_pipeline  # noqa: E402
from film_engine.tools.storyboard import documents  # noqa: E402


def tc(frame: int, fps: int) -> str:
    seconds, frames = divmod(frame, fps)
    return f"{seconds // 60:02}:{seconds % 60:02}:{frames:02}"


def load(config_path: Path):
    pipeline = load_pipeline(config_path=config_path)
    paths = pipeline["paths"]
    script = json.loads(paths["narration"].read_text(encoding="utf-8"))
    timing = json.loads(paths["timeline"].read_text(encoding="utf-8"))
    doc = paths["storyboard"].read_text(encoding="utf-8")
    sections = {}
    for match in re.finditer(r"^## (\d+)\s+(.+?)\s+(\d+:\d+:\d+–\d+:\d+:\d+)$", doc, re.M):
        end = doc.find("\n## ", match.end())
        sections[int(match[1])] = (
            match[2],
            match[3],
            doc.count("\n", 0, match.start()) + 1,
            doc[match.start() : end if end >= 0 else None].strip(),
        )
    return pipeline, script, timing, sections


def describe(project, index: int) -> dict:
    pipeline, script, timing, sections = project
    root = pipeline["root"]
    paths = pipeline["paths"]
    scene = script["scenes"][index]
    meta = pipeline["scenes"][index]
    start = scene["start_frame"]
    end = start + scene["duration_frames"]
    title, span, line, body = sections.get(index, ("", "", None, ""))

    src_abs = paths["anim_dir"] / "src/scenes" / f"{meta['component']}.tsx"
    src_rel = src_abs.relative_to(root).as_posix()
    source = src_abs.read_text(encoding="utf-8") if src_abs.is_file() else ""
    bindings = re.findall(r"""<PlateLayer\b[^>]*?\bsceneId=["']([^"']+)["']""", source)
    permitted = {meta["id"]}
    if meta.get("bridge_to_next"):
        permitted.add(pipeline["scenes"][index + 1]["id"])
    if set(bindings) != permitted:
        raise ValueError(f"{src_rel} needs plate bindings for {sorted(permitted)}. Found {bindings}")
    actual = {s["id"]: s["plate"] for s in pipeline["scenes"]}[meta["id"]]
    clips = re.findall(r"""src:\s*["']([^"']+\.mp4)["'],\s*loopFrames:\s*(\d+)""", source)
    catalog = meta.get("clip_catalog")
    if catalog:
        assets = json.loads(paths[catalog].read_text(encoding="utf-8"))
        if not assets.get("clips") or paths[catalog].name not in source:
            raise ValueError(f"{src_rel} is missing its declared video catalog")
        for clip in assets["clips"]:
            if not 0 <= clip["start_source"] < clip["loopFrames"]:
                raise ValueError(f"Invalid source window for {clip['src']}")
            clips.append((clip["src"], clip["loopFrames"]))
    public_rel = paths["public_dir"].relative_to(root).as_posix()
    plates_rel = paths["plates_dir"].relative_to(root).as_posix()

    cues = []
    for cue in scene["cues"]:
        timestamp = timing["voice"].get(cue["id"], {})
        cues.append(
            dict(id=cue["id"], text=cue["text"], start=timestamp.get("start"), end=timestamp.get("end"))
        )
    return dict(
        index=index,
        id=scene["id"],
        component=meta["component"],
        expected_plate=meta.get("plate"),
        title=title,
        start=start,
        end_exclusive=end,
        timecode=f"{tc(start, script['fps'])}–{tc(end, script['fps'])}",
        source=src_rel,
        plate=f"{plates_rel}/{actual}" if actual else None,
        clips={f"{public_rel}/{name}": int(count) for name, count in clips},
        storyboard=paths["storyboard"].relative_to(root).as_posix(),
        line=line,
        storyboard_timecode=span,
        script=paths["narration"].relative_to(root).as_posix(),
        cues=cues,
        notes=body,
    )


def at_frame(script: dict, frame: int) -> int:
    for i, scene in enumerate(script["scenes"]):
        if scene["start_frame"] <= frame < scene["start_frame"] + scene["duration_frames"]:
            return i
    raise ValueError(f"Frame out of range 0–{script['total_frames'] - 1}")


def check_video(path: Path, fps: int, minimum: int, is_plate: bool = False) -> None:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stream = json.loads(result.stdout)["streams"][0]
    num, den = map(int, stream["avg_frame_rate"].split("/"))
    if is_plate:
        w, h = int(stream["width"]), int(stream["height"])
        if w <= 0 or h <= 0 or w % 2 != 0 or h % 2 != 0:
            raise ValueError(f"Plate requires positive even dimensions, got {stream}")
    if num != fps * den or int(stream["nb_frames"]) < minimum:
        raise ValueError(f"Expected {fps} fps and >= {minimum} frames, got {stream}")


def check(project, media: bool = False) -> dict:
    pipeline, script, timing, sections = project
    root = pipeline["root"]
    paths = pipeline["paths"]
    errors: list[str] = []
    try:
        checked_motion_profiles(pipeline)
    except ValueError as exc:
        errors.append(str(exc))
    fps = script["fps"]
    voice = timing["voice"]

    root_tsx = paths["anim_dir"] / "src/Root.tsx"
    render_ctx = paths["anim_dir"] / "src/renderContext.ts"
    registry = root_tsx.read_text(encoding="utf-8")
    ctx_text = render_ctx.read_text(encoding="utf-8") if render_ctx.is_file() else ""
    if pipeline["config_path"].name not in registry and pipeline["config_path"].name not in ctx_text:
        errors.append(f"{root_tsx.relative_to(root)} (or renderContext.ts) must import {pipeline['config_path'].name}")

    expected = 0
    ids: list[str] = []
    if timing["scriptHash"] != script_hash(script):
        errors.append(f"{paths['timeline'].name} is out of sync with {paths['narration'].name}; regenerate audio")
    if "shot_notes" in paths:
        for doc, expected_text in documents(pipeline).items():
            if not doc.is_file() or doc.read_text(encoding="utf-8") != expected_text:
                errors.append(f"Stale {doc.name}. Run film-engine storyboard")
    if pipeline["edit"]:
        from film_engine.tools.word_audit import checked_timeline
        checked_timeline(pipeline)
    if set(sections) != set(range(len(script["scenes"]))):
        errors.append(f"{paths['storyboard'].name} act numbers do not match {paths['narration'].name}")

    raw_clips: dict[str, int] = {}
    plates: dict[str, int] = {}
    for i, scene in enumerate(script["scenes"]):
        info = describe(project, i)
        label = scene["id"]
        start, end = info["start"], info["end_exclusive"]
        if start != expected or end <= start:
            errors.append(f"{label} should start at frame {expected}, got [{start}, {end})")
        expected = end
        binding = rf"""["']{re.escape(label)}["']\s*:\s*{re.escape(info['component'])}\b"""
        if not re.search(binding, registry):
            errors.append(f"{label} is missing its component binding ({info['component']}) in Root.tsx")
        if not info["plate"] or info["source"] not in info["notes"] or info["plate"] not in info["notes"]:
            errors.append(f"{label} scene code, plate, and storyboard reference are inconsistent ({info['source']})")
        if info["plate"]:
            if info["expected_plate"] and Path(info["plate"]).name != info["expected_plate"]:
                errors.append(
                    f"{label} component plate {Path(info['plate']).name} != manifest plate {info['expected_plate']}"
                )
            plates[info["plate"]] = act_plate_frames(pipeline, i, fps)
        raw_clips.update(info["clips"])
        if info["timecode"] != info["storyboard_timecode"]:
            errors.append(f"{label} storyboard heading timecode mismatch, expected {info['timecode']}")
        previous = start - scene.get("voice_preroll_frames", 0)
        for cue, entry in zip(scene["cues"], info["cues"]):
            key = cue["id"]
            ids.append(key)
            if key not in voice:
                errors.append(f"{label} missing voice timestamp {key}")
                continue
            a, b = entry["start"], entry["end"]
            if "recording_sha256" in cue:
                recording = paths["audio_takes"] / (key + ".wav")
                if (not recording.is_file() or
                        hashlib.sha256(recording.read_bytes()).hexdigest() != cue["recording_sha256"]):
                    errors.append(f"{label} missing or mismatched recording for {key}")
            gap = cue.get("gap_frames", frames_for_ms(script, "cue_gap"))
            offset = start + cue["offset_frame"] if "offset_frame" in cue else previous + gap
            if not (previous <= a < b <= end and a == offset and voice[key]["sceneId"] == label):
                errors.append(f"{label} cue {key} timing mismatch: expected start {offset}, got {a}–{b}")
            previous = b
            text = cue["text"].replace("|", r"\|")
            if f"| {tc(a, fps)}–{tc(b, fps)} | {text} |" not in info["notes"]:
                errors.append(f"{label} cue {key} text or timecode missing in {info['storyboard']} (line {info['line']})")

    if expected != script["total_frames"]:
        errors.append(f"Final act ends at {expected}, expected total_frames {script['total_frames']}")
    if len(ids) != len(set(ids)) or set(ids) != set(voice):
        errors.append("Duplicate cue IDs or mismatch with generated timeline JSON")
    else:
        try:
            if subtitles(script, voice) != timing["subtitles"]:
                errors.append("Generated timeline subtitles do not match narration cues")
        except (KeyError, ValueError) as exc:
            errors.append(f"Subtitle grouping error: {exc}")

    manifest_path = root / "assets.manifest.json"
    if manifest_path.is_file():
        from film_engine.tools.assets import load_manifest, verify_manifest

        manifest, _, _ = load_manifest(manifest_path, root=root)
        errors.extend(verify_manifest(manifest, root, include_toolchains=media)["errors"])

    output_dir = paths["output_dir"].resolve()
    for doc_path in (root / "README.md", paths["storyboard"]):
        if not doc_path.is_file():
            continue
        for link in set(re.findall(r"\]\(([^)]+)\)", doc_path.read_text(encoding="utf-8"))):
            if re.match(r"^[a-z]+:|^#", link):
                continue
            target = (doc_path.parent / link.split("#")[0]).resolve()
            if not media and target.is_relative_to(output_dir):
                continue
            if not target.exists():
                errors.append(f"{doc_path.relative_to(root)} broken link: {link}")

    for name, minimum in raw_clips.items():
        path = root / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"Missing or empty clip: {name}")
        elif media:
            try:
                check_video(path, fps, minimum)
            except (ValueError, IndexError, KeyError, subprocess.CalledProcessError) as exc:
                errors.append(f"{name} video check failed: {exc}")

    if media:
        for name, minimum in plates.items():
            path = root / name
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"Missing or empty generated plate: {name}")
            else:
                try:
                    check_video(path, fps, minimum, is_plate=True)
                except (ValueError, IndexError, KeyError, subprocess.CalledProcessError) as exc:
                    errors.append(f"{name} video check failed: {exc}")
        mix_path = paths["audio_mix"]
        try:
            with wave.open(str(mix_path), "rb") as mix:
                if mix.getnframes() * fps != script["total_frames"] * mix.getframerate():
                    errors.append(f"{mix_path.relative_to(root)} duration does not match script total_frames")
        except (OSError, EOFError, wave.Error) as exc:
            errors.append(f"{mix_path.relative_to(root)} missing or unreadable: {exc}")

    return dict(
        ok=not errors,
        scenes=len(script["scenes"]),
        frames=expected,
        cues=len(ids),
        videos=len(raw_clips) + (len(plates) if media else 0),
        errors=errors,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to pipeline.json manifest")
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("list", "scene", "frame", "check"):
        sub = commands.add_parser(name)
        sub.add_argument("--json", action="store_true")
        if name in ("scene", "frame"):
            sub.add_argument("number", type=int)
        if name == "check":
            sub.add_argument(
                "--media",
                action="store_true",
                help="Validate generated plates, audio mix, and video streams with ffprobe",
            )
    args = parser.parse_args()
    project = load(args.config)
    pipeline, script, _, _ = project

    if args.action == "check":
        result = check(project, args.media)
        message = "\n".join(result["errors"]) or (
            "{scenes} acts · {frames} frames · {cues} cues · {videos} video assets verified".format(**result)
        )
    elif args.action == "list":
        result = []
        for i in range(len(script["scenes"])):
            item = describe(project, i)
            result.append({k: item[k] for k in ("index", "id", "title", "start", "end_exclusive", "source", "line")})
        message = "\n".join("{index}  [{start:4}, {end_exclusive:4})  {title}  {source}".format(**r) for r in result)
    else:
        i = at_frame(script, args.number) if args.action == "frame" else args.number
        if not 0 <= i < len(script["scenes"]):
            raise ValueError(f"Scene index out of range 0–{len(script['scenes']) - 1}")
        result = describe(project, i)
        message = f"{result['storyboard']}:{result['line']}  ·  {result['source']}  ·  {result['script']}\n"
        if args.action == "frame":
            result["local_frame"] = args.number - result["start"]
            result["active_cues"] = [
                c["id"] for c in result["cues"]
                if c["start"] is not None and c["start"] <= args.number < c["end"]
            ]
            message += (
                f"Global frame {args.number}, scene-local frame {result['local_frame']}, "
                f"active cues: {', '.join(result['active_cues']) or 'none'}\n"
            )
            meta = pipeline["scenes"][i]
            prev_meta = pipeline["scenes"][i - 1] if i > 0 else None
            if meta.get("bridge_to_next") and i + 1 < len(pipeline["scenes"]):
                lead = int(meta["bridge_to_next"]["lead_frames"])
                bridge_start = script["scenes"][i]["duration_frames"] - lead
                if result["local_frame"] >= bridge_start:
                    nxt = pipeline["scenes"][i + 1]
                    result["bridge_plate"] = nxt["plate"]
                    result["bridge_frame"] = result["local_frame"] - bridge_start
                    message += f"Continuous shot {nxt['plate']}, plate frame {result['bridge_frame']} (0-based)\n"
            elif meta.get("lead_in_frames"):
                result["bridge_plate"] = meta["plate"]
                result["bridge_frame"] = result["local_frame"] + int(meta["lead_in_frames"])
                message += f"Continuous shot {meta['plate']}, plate frame {result['bridge_frame']} (0-based)\n"
            if meta["enter_overlap"] > 0 and result["local_frame"] < meta["enter_overlap"] and prev_meta:
                previous = describe(project, i - 1)
                result["outgoing_source"] = previous["source"]
                message += f"Within cross-dissolve from {previous['source']}\n"
        message += "\n" + result["notes"]
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else message)
    return int(args.action == "check" and not result["ok"])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, wave.Error, EOFError) as error:
        message = f"Failed to inspect project: {error}"
        if "--json" in sys.argv:
            print(json.dumps({"ok": False, "errors": [message]}, ensure_ascii=False))
            sys.exit(1)
        sys.exit(message)
