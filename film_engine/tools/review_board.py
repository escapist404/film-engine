"""Generate a self-contained local viewer, using the audited cuts and their clocks."""

import argparse
import csv
from html import escape
import json
import math
from pathlib import Path

from film_engine.tools.compare_shots import fingerprint, movie_info
from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, scale_frames, total_output_frames


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def edition_clock(group, events, words, fps, length, base_fps):
    """Rebuild one cut's chapters from its own narration, storyboard and measured events."""
    story = read(group / "storyboard.json")
    script_path = group / "narration.json"
    script = read(script_path) if script_path.is_file() else None
    rate = script["fps"] if script else base_fps
    if type(rate) is not int or rate <= 0:
        raise ValueError(f"Invalid narration clock in {group}")

    # The first archived editions may have only the measured event table.
    # A global frame minus its local frame is that edition's actual scene start.
    starts = {}
    for event in events:
        scene = event["scene"]
        frame, local, sec = (float(event[name]) for name in ("frame", "local", "sec"))
        if not all(math.isfinite(v) for v in (frame, local, sec)):
            raise ValueError(f"Invalid event time in {group}")
        start = round(frame - local)
        if (abs(frame - local - start) > 1e-6 or starts.setdefault(scene, start) != start or
                abs(sec * rate - frame) > 1e-4 or local < 0):
            raise ValueError(f"Inconsistent event clock for {event['event']} in {group}")
    order = sorted(starts, key=starts.get)
    if not order or starts[order[0]] != 0 or set(order) != set(story):
        raise ValueError(f"Missing or unknown chapters in {group}")
    clock = {}
    if script is not None:
        scenes = script["scenes"]
        ends = [s["start_frame"] + s["duration_frames"] for s in scenes]
        if ([s["id"] for s in scenes] != order or
                [s["start_frame"] for s in scenes] != [starts[key] for key in order] or
                ends != [starts[key] for key in order[1:]] + [script["total_frames"]] or
                scale_frames(script["total_frames"], fps, rate) != length):
            raise ValueError(f"Narration and event chapters disagree in {group}")
        cues = [cue for scene in scenes for cue in scene["cues"]]
        if ([(cue["id"], token) for cue in cues for token in cue["text"].split()] !=
                [(row["cue"], row["word"]) for row in words]):
            raise ValueError(f"Wrong narration for {group}")
        if cues and all(c.get("recording_sha256") for c in cues) and any(c.get("silence_edits") for c in cues):
            clock["voice_note"] = "B 版沿用原录音，调整了停顿和入点。"

    indices = {key: n for n, key in enumerate(order)}
    bounds = [scale_frames(starts[key], fps, rate) for key in order] + [length]
    if any(a >= b for a, b in zip(bounds, bounds[1:])):
        raise ValueError(f"Empty or overlapping chapters in {group}")
    clock["acts"] = [[n, bounds[n], story[key]["title"][1]] for n, key in enumerate(order)]
    notes = {f"a{n}.{event}": zh for n, key in enumerate(order) for event, _, zh in story[key]["shots"]}
    clock["events"] = []
    for event in events:
        key = event["event"]
        chapter = indices[event["scene"]]
        position = float(event["frame"]) * fps / rate
        if not bounds[chapter] <= math.floor(position + .5) < bounds[chapter + 1]:
            raise ValueError(f"Event outside its chapter: {key} in {group}")
        clock["events"].append([key, position, event["foley"], notes.get(key, ""), chapter])
    clock["events"].sort(key=lambda row: row[1])
    return clock


def make_index(pipeline, directory):
    """Only expose editions with a movie, report, matching digest and complete tables."""
    root = directory.resolve()
    entries = read(root / "editions.json")
    data = []
    reference = None
    for i, spec in enumerate(entries):
        group = root / ("original" if i == 0 else f"r{i}")
        movie, = group.glob("*.mp4")
        width, height, fps, length = info = movie_info(movie)
        if reference is None:
            reference = info
        if reference != info or length != total_output_frames(pipeline, fps):
            raise ValueError(f"Unmatched duration or render spec on {movie}")
        def link(path):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
            return path.resolve().relative_to(root).as_posix()
        entry = dict(spec, path=link(movie), hash=fingerprint(movie))
        entry["links"] = {label:link(group / name) for label, name in spec.get("links", {}).items()}
        # Only advertise verified local stems, even if edition notes contain a path.
        for track in ("voice", "foley"):
            entry.pop(track, None)
        if i == 0 and spec.get("voice_sha256"):
            original_voice = group / "voice.wav"
            if original_voice.is_file():
                if fingerprint(original_voice) != spec["voice_sha256"]:
                    raise ValueError(f"Wrong original narration: {original_voice}")
                entry["voice"] = link(original_voice)
        if i:
            report = read(movie.with_suffix(".audit.json"))
            alignment = report["alignment"]
            if entry["hash"] != report["sha256"] or report["decoded_frames"] != length:
                raise ValueError(f"Audit mismatch on {movie}")
            paths = [movie.with_suffix(ext) for ext in (".events.csv", ".words.csv", ".audit.json", ".captions.json")]
            trace = read(paths[-1])
            if (trace["movie_sha256"] != entry["hash"] or trace["fps"] != fps or
                    trace["timeline_sha256"] != alignment["timeline_sha256"]):
                raise ValueError(f"Unbound caption trace on {movie}")
            # Earlier editions measured individual words. Keep their audit files
            # intact and only display whole-phrase coverage for the new schema.
            if "measured_phrases" in alignment:
                samples = trace["samples"]
                phases = alignment["fade_in_frames"] + alignment["stable_phrase_frames"] + alignment["fade_out_frames"]
                if (alignment["caption_trace_sha256"] != fingerprint(paths[-1]) or
                        not (len({s["id"] for s in samples}) == alignment["phrases"] == alignment["measured_phrases"]) or
                        not (len({s["frame"] for s in samples}) == len(samples) == alignment["expected_phrase_frames"]
                             == alignment["measured_phrase_frames"] == phases) or
                        alignment["stable_phrase_frames"] != alignment["verified_ink_frames"]):
                    raise ValueError(f"Incomplete phrase audit on {movie}")
            events, words = map(records, paths[:2])
            if len(words) != alignment["words"] or len(events) != alignment["events"]:
                raise ValueError(f"Missing word/event rows in {group}")
            entry["reports"] = {k:link(p) for k,p in zip(("独立审片","事件表","词级表","技术报告","字幕轨迹"),[group/"audit.md",*paths])}
            mix_path = group / "foley_report.json"
            if mix_path.is_file():
                mix = read(mix_path)
                if mix["timeline_sha256"] != trace["timeline_sha256"]:
                    raise ValueError(f"Audio and captions come from different cuts: {group}")
                for track in ("foley", "voice"):
                    audio = group / (track + ".wav")
                    if fingerprint(audio) != mix[track + "_sha256"]:
                        raise ValueError(f"Wrong source recording: {audio}")
                    entry[track] = link(audio)
                entry["reports"]["混音报告"] = link(mix_path)
                variants = group / "clips" / "review-tracks.json"
                if variants.is_file():
                    extra = read(variants)
                    sound = variants.with_name("dialogue-foley.wav")
                    if (extra["movie_sha256"] != entry["hash"] or
                            extra["timeline_sha256"] != trace["timeline_sha256"] or
                            extra["mix_sha256"] != mix["mix_sha256"] or
                            extra["dialogue"]["sha256"] != fingerprint(sound)):
                        raise ValueError(f"Different cut in dialogue review: {group}")
                    entry["dialogue"] = link(sound)
                    for name, label in (("picture", "无声画面"), ("dialogue-foley", "无配乐审片")):
                        path = variants.with_name(name + ".mp4")
                        if fingerprint(path) != extra[name]:
                            raise ValueError(f"Review movie changed: {path}")
                        entry["reports"][label] = link(path)
                matches = movie.with_suffix(".foley.json")
                if matches.is_file():
                    fit = read(matches)
                    table = matches.with_suffix(".csv")
                    if (entry["hash"] != fit["media_sha256"] or
                            fingerprint(mix_path) != fit["report_sha256"] or
                            fingerprint(table) != fit["csv_sha256"] or
                            len(records(table)) != alignment["foley_layers"]):
                        raise ValueError(f"Foley table does not match the cut: {group}")
                    entry["reports"]["拟音定位"] = link(table)
                    entry["reports"]["匹配统计"] = link(matches)
            entry["stats"] = {k: alignment[k] for k in ("takes", "events", "foley_layers", "decoded_levels")}
            entry["stats"]["word_count"] = len(words)
            if "measured_phrases" in alignment:
                entry["stats"].update({k: alignment[k] for k in ("phrases", "measured_phrases", "verified_ink_frames")})
            entry.update(edition_clock(group, events, words, fps, length, pipeline["base_fps"]))
            if (group / "narration.json").is_file():
                entry["reports"]["旁白稿"] = link(group / "narration.json")
        data.append(entry)
    if len(data) < 2:
        raise ValueError("At least one audited comparison is required")
    payload = json.dumps(dict(cuts=data,spec=reference), ensure_ascii=False, separators=(",",":"))
    template = Path(__file__).with_name("review_player.html").read_text(encoding="utf-8")
    result = (
        template.replace("{{BRAND}}", escape(pipeline["brand"]))
        .replace("/*REVIEW_DATA*/", payload.replace("<", r"\u003c"))
    )
    (root / "index.html").write_text(result, encoding="utf-8")
    print(root / "index.html",len(data)-1,"audited rounds")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    ap.add_argument("--directory",type=Path)
    args=ap.parse_args()
    pipeline=load_pipeline(args.config)
    make_index(pipeline,args.directory or (pipeline["paths"]["output_dir"]/"review"))
