"""Verify spoken phrases, CTC timing, measured text layout and decoded AAC audio."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from typing import NamedTuple

from film_engine.audio.timeline import display_tokens, script_hash, subtitles
from film_engine.tools.render_spec import motion_knots, motion_time, resolve_events, shot_windows


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked_timeline(pipeline):
    paths, audit = pipeline["paths"], pipeline["audit"]
    data = json.loads(paths["timeline"].read_text(encoding="utf-8"))
    script = json.loads(paths["narration"].read_text(encoding="utf-8"))
    events = resolve_events(pipeline, data)
    if data["scriptHash"] != script_hash(script) or data["events"] != events:
        raise ValueError("Narration or event map does not match the current edit")
    if data["subtitles"] != subtitles(script, data["voice"]):
        raise ValueError("Stale caption grouping")
    fps = pipeline["base_fps"]
    previous = 0
    ids = []
    for scene in pipeline["scenes"]:
        sid = scene["id"]
        shot_windows(scene, events, fps)
        knots = motion_knots(scene, events)
        if [list(k) for k in knots] != data["motion"][sid]:
            raise ValueError(f"Stale motion curve in {sid}")
        for a, b in zip(knots, knots[1:]):
            if a[0] >= b[0] or a[1] >= b[1]:
                raise ValueError(f"Nonmonotonic {sid} curve")
        for cue in scene["cues"]:
            key = cue["id"]
            ids.append(key)
            take = data["voice"][key]
            if key in ids[:-1] or take["sceneStart"] != scene["start_frame"]:
                raise ValueError(f"Mismatched cue {key}")
            if [t["word"] for t in take["tokens"]] != display_tokens(cue["text"], script.get("lang", "en")):
                raise ValueError(f"{key} lost a repeated word or a marker")
            for token in take["tokens"]:
                lo, hi = token["start_frame"], token["end_frame"]
                if not (take["start"] <= lo < hi <= take["end"] and
                        previous <= token["start_sec"] < token["end_sec"] and
                        max(abs(token[edge+"_sec"] * fps - token[edge+"_frame"]) for edge in ("start", "end")) <= .501):
                    raise ValueError(f"Time bounds failed for {key} {token}")
                previous = token["end_sec"]
        for name, event in events.items():
            if event["sceneId"] != sid:
                continue
            if "pose" in event:
                native = motion_time(knots, event["local"]) + scene["blender"].get("time_origin", 1)
                if abs(native - event["pose"]) > 1e-6:
                    raise ValueError(f"{name} not sampled on its key pose")
            if "source_pose" in event:
                native = motion_time(knots, event["local"]) + scene["blender"].get("time_origin", 1)
                if abs(native - event["source_pose"]) / fps * audit["sample_rate"] > 1:
                    raise ValueError(f"{name} no longer coincides with the object's contact")
            if "word_frame" in event and not (
                -audit["max_word_lead_frames"] <= event["frame"] - event["word_frame"] <= audit["max_word_lag_frames"]
            ):
                raise ValueError(f"{name} falls outside allowed speech window")
    if set(ids) != set(data["voice"]):
        raise ValueError("Unexpected narration take")
    return data


def audio_offset(reference, actual, time, sr):
    """Normalized local cross-correlation around a word, returning lag and similarity.

    This tests encoder timing against the mixed PCM. It cannot measure linguistic
    onset uncertainty, so the separate CTC score and reference times are retained.
    """
    import numpy as np

    span, shift = round(sr*.16), round(sr*.035)
    center = min(max(round(time*sr), span+shift), min(len(reference), len(actual))-span-shift)
    x = reference[center-span:center+span].astype(np.float64)
    y = actual[center-span-shift:center+span+shift].astype(np.float64)
    x -= x.mean()
    s, ss = np.cumsum(np.r_[0., y]), np.cumsum(np.r_[0., y*y])
    norm = ss[len(x):] - ss[:-len(x)] - (s[len(x):] - s[:-len(x)])**2/len(x)
    scores = np.correlate(y, x, "valid") / np.sqrt(np.maximum(norm*np.dot(x, x), 1e-24))
    peak = int(np.argmax(scores))
    return round((peak-shift)*1000/sr, 4), round(float(scores[peak]), 6)


def csv_table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def loudness(master):
    job = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(master),
                          "-vn", "-af", "loudnorm=print_format=json", "-f", "null", "-"],
                         text=True, capture_output=True, check=True)
    # FFmpeg may append a muxer summary or progress report after loudnorm.
    marker = job.stderr.rindex('"input_i"')
    readout, _ = json.JSONDecoder().raw_decode(job.stderr, job.stderr.rindex("{", 0, marker))
    return {name: float(readout["input_" + k]) for name, k in (
        ("integrated_lufs", "i"), ("lra_lu", "lra"), ("true_peak_dbtp", "tp"))}


class Phrase(NamedTuple):
    id: str
    role: str
    text: str
    phase: str = "stable"
    opacity: float = 1.


def output_tick(frame, base_fps, fps):
    """First output sample at or after a native frame, including exact boundaries."""
    return math.ceil(frame * fps / base_fps - 1e-7)


def expected_ink(data, settings, base_fps, fps):
    """Build whole-line expectations from the transcript, independent of browser layout.

    A spoken pause stays inside the same phrase. Fade handles outside the first
    and last spoken boundaries are deliberately excluded from the measurement.
    """
    titles = set(settings.get("title_cue_ids", ()))
    hidden = set(settings.get("hidden_cue_ids", ()))
    if titles & hidden or not titles <= data["voice"].keys():
        raise ValueError("Invalid spoken title configuration")
    displayed, expected, names = {}, {}, set()
    fade = base_fps * settings["phrase_fade_seconds"]
    if not math.isfinite(fade) or fade <= 0:
        raise ValueError("Caption fade must be positive")

    def smooth(t):
        u = min(1., max(0., t))
        return u * u * (3. - 2. * u)

    def track(phrase, tokens, line=None):
        if not phrase.id or phrase.id in names or not phrase.text.strip() or not tokens:
            raise ValueError(f"Empty or duplicate phrase {phrase.id}")
        names.add(phrase.id)
        for word in tokens:
            start = word["start_frame"]
            if start in displayed:
                raise ValueError(f"Repeated visible word at tick {start}")
            displayed[start] = phrase.id
        lo = output_tick(tokens[0]["start_frame"], base_fps, fps)
        hi = output_tick(tokens[-1]["end_frame"], base_fps, fps)
        if lo < 0 or hi <= lo:
            raise ValueError(f"No measurable span for {phrase.id}")
        steady = False
        for n in range(lo, hi):
            if n in expected:
                raise ValueError(f"Two spoken phrases on frame {n}")
            sample = phrase
            if line is not None:
                center = (n + .5) * base_fps / fps
                before = (center - line["startFrame"]) / fade
                after = (line["endFrame"] + 1 - center) / fade
                if min(before, after) < 1 - 1e-9:
                    sample = phrase._replace(phase="fade_in" if before < after else "fade_out",
                                             opacity=smooth(before) * smooth(after))
            steady |= sample.phase == "stable"
            expected[n] = sample
        if not steady:
            raise ValueError(f"No stable reading interval for {phrase.id}")

    for line in data["subtitles"]:
        if line["cueId"] not in titles | hidden:
            track(Phrase(line["id"], "caption", line["text"]), line["tokens"], line)
    for cue in sorted(titles):
        tokens = data["voice"][cue]["tokens"]
        track(Phrase(cue, "title", " ".join(w["word"] for w in tokens)), tokens)
    spoken = [t["start_frame"] for key, take in data["voice"].items() if key not in hidden
              for t in take["tokens"]]
    if sorted(spoken) != sorted(displayed):
        raise ValueError("Spoken words and visible phrases do not match")
    return displayed, expected


def check_phrases(samples, expected):
    """Require one stationary, complete line or title union on every spoken frame."""
    def title_words(text):
        return re.findall(r"[^\W_]+", text.casefold())

    captured, boxes, seen = {}, {}, set()
    # Browser boxes are normalized, rounded to six decimal places.
    epsilon = 1.000001e-6
    for sample in samples:
        n = sample.get("frame")
        if type(n) is not int or n not in expected or n in seen:
            raise ValueError(f"Unexpected or duplicate phrase on frame {n}")
        seen.add(n)
        phrase = expected[n]
        if (sample.get("id"), sample.get("role")) != (phrase.id, phrase.role):
            raise ValueError(f"Expected {phrase.role} {phrase.id} on frame {n}")
        opacity = sample.get("opacity")
        if (type(opacity) not in (int, float) or not 0 <= opacity <= 1 or
                abs(opacity - phrase.opacity) > epsilon):
            raise ValueError(f"Incorrect opacity for {phrase.id} on frame {n}: {opacity} vs {phrase.opacity:.6f}")
        text = sample.get("text")
        if not isinstance(text, str) or not (
            title_words(text) == title_words(phrase.text) if phrase.role == "title" else text == phrase.text
        ):
            raise ValueError(f"Incorrect or incomplete {phrase.id} text on frame {n}")
        box = sample.get("box")
        if not (isinstance(box, list) and len(box) == 4 and
                all(type(v) in (int, float) and math.isfinite(v) for v in box)):
            raise ValueError(f"Unmeasured {phrase.id} on frame {n}")
        x, y, w, h = box
        if x < 0 or y < 0 or min(w, h) <= 0 or x + w > 1 + epsilon or y + h > 1 + epsilon:
            raise ValueError(f"Clipped {phrase.id} on frame {n}")
        initial = boxes.setdefault(phrase.id, box)
        if max(abs(a-b) for a, b in zip(box, initial)) > epsilon:
            raise ValueError(f"Moving or resizing {phrase.id} on frame {n}")
        captured.setdefault(phrase.id, []).append(n)
    missing = sorted(expected.keys() - seen)
    if missing:
        raise ValueError(f"Missing {len(missing)} spoken frames: {missing[:12]}")
    return {key: sorted(frames) for key, frames in captured.items()}, boxes


class InkReading(NamedTuple):
    pixels: int
    contrast: int
    overlap: float


def measure_ink(rect, initial):
    """Check neutral strokes and luma contrast against the first stable sample."""
    import numpy as np

    if not rect.size or rect.shape[1] < 4:
        raise ValueError("Empty text region")
    # The high tail must contain bright strokes, with local dark space between
    # them. Test all four horizontal sections so a single glint cannot pass.
    r, g, b = rect.astype(np.uint16).transpose(2, 0, 1)
    luma = (54*r + 183*g + 19*b + 128) >> 8
    low, high = np.percentile(luma, [20, 98])
    bright = (luma >= 160) & (np.ptp(rect, axis=2) <= 30)
    if high - low < 100 or any(part.mean() < .025 for part in np.array_split(bright, 4, axis=1)):
        raise ValueError("Missing or low-contrast text")
    if initial is None:
        initial = bright
    if initial.shape != bright.shape:
        raise ValueError("Changing text dimensions")
    overlap = np.count_nonzero(bright & initial) / np.count_nonzero(bright | initial)
    if overlap < .8:
        raise ValueError(f"Unstable text mask ({overlap:.3f} overlap)")
    return InkReading(int(bright.sum()), int(high - low), round(overlap, 5)), initial


def check_ink(master, samples, canvas_width):
    """Verify full phrases in the decoded movie, independent of browser text checks."""
    import numpy as np

    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "json",
        "-show_entries", "stream=width,height", str(master)]))["streams"][0]
    w = min(probe["width"], canvas_width // 2)
    h = 2 * round(probe["height"] * w / (2 * probe["width"]))
    size = w*h*3
    jobs = {s["frame"]: s for s in samples}
    readings, boxes = {}, {}
    current, initial = None, None
    with subprocess.Popen([
        "ffmpeg", "-v", "error", "-xerror", "-threads", "6", "-i", str(master), "-an",
        "-vf", f"scale={w}:{h}:flags=bilinear,format=rgb24",
        "-fps_mode", "passthrough", "-f", "rawvideo", "-"], stdout=subprocess.PIPE) as proc:
        n = 0
        while True:
            frame = proc.stdout.read(size)
            if not frame:
                break
            if len(frame) != size:
                raise ValueError(f"Incomplete decoded frame {n}")
            if n in jobs:
                job = jobs[n]
                if job["id"] != current:
                    current, initial = job["id"], None
                x, y, width, height = boxes.setdefault(current, job["box"])
                rect = np.frombuffer(frame, dtype=np.uint8).reshape((h, w, 3))[
                    int(y*h):math.ceil((y+height)*h), int(x*w):math.ceil((x+width)*w)]
                try:
                    readings[n], initial = measure_ink(rect, initial)
                except ValueError as exc:
                    proc.terminate()
                    raise ValueError(f"{current} on frame {n}: {exc}") from exc
            n += 1
        if proc.wait():
            raise RuntimeError("Unable to verify phrase pixels")
    missing = sorted(jobs.keys() - readings.keys())
    if missing:
        raise ValueError(f"No decoded text on {len(missing)} frames: {missing[:12]}")
    return readings


def audit_words(pipeline, master: Path, fps: int, sha, reference, actual, sr, require_trace=False):
    paths, cfg = pipeline["paths"], pipeline["audit"]
    data = checked_timeline(pipeline)
    base_fps, events = pipeline["base_fps"], data["events"]
    folder = paths["audit_dir"]
    folder.mkdir(parents=True, exist_ok=True)
    annotations = folder / master.with_suffix(".captions.json").name
    displayed, expected = expected_ink(data, pipeline["subtitles"], base_fps, fps)
    captured, boxes, pixels = {}, {}, {}
    trace_sha, max_opacity_error = None, None
    if annotations.exists():
        trace_bytes = annotations.read_bytes()
        trace_sha = hashlib.sha256(trace_bytes).hexdigest()
        trace = json.loads(trace_bytes)
        if (trace["movie_sha256"] != sha or trace["fps"] != fps or
                trace["timeline_sha256"] != digest(paths["timeline"])):
            raise ValueError(f"Stale render trace {annotations}")
        captured, boxes = check_phrases(trace["samples"], expected)
        max_opacity_error = max((abs(s["opacity"] - expected[s["frame"]].opacity)
                                 for s in trace["samples"]), default=None)
        if require_trace:
            stable = [s for s in trace["samples"] if expected[s["frame"]].phase == "stable"]
            pixels = check_ink(master, stable, pipeline["canvas_w"])
    elif require_trace:
        raise FileNotFoundError(f"Missing measured caption trace: {annotations}")
    phrases = {p.id: p for p in expected.values()}
    steady_counts = {name: sum(expected[n].phase == "stable" for n in frames)
                     for name, frames in captured.items()}
    drifts, similarities, rows = [], [], []
    for key, cue in data["voice"].items():
        for i, token in enumerate(cue["tokens"]):
            frame = token["start_frame"]
            lag, sim = audio_offset(reference, actual, token["start_sec"], sr)
            drifts.append(abs(lag))
            similarities.append(sim)
            name = displayed.get(frame, "")
            phrase = phrases.get(name)
            seen = captured.get(name, [])
            if seen:
                lo = output_tick(frame, base_fps, fps)
                hi = output_tick(token["end_frame"], base_fps, fps)
                if lo < seen[0] or hi > seen[-1] + 1:
                    raise ValueError(f"{name} truncates {key} word {i}")
            anchors = [k for k, e in events.items() if e.get("cue") == key and e.get("token") == i]
            rows.append(dict(cue=key, index=i, word=token["word"], start_sec=token["start_sec"],
                             end_sec=token["end_sec"], start_frame=frame, end_frame=token["end_frame"],
                             ctc_char_score=token["ctc_char_score"], ctc_start_sec=token["ctc_start_sec"],
                             subtitle=name, role=phrase.role if phrase else "",
                             phrase_text=phrase.text if phrase else "",
                             phrase_fps=fps if seen else "",
                             phrase_start_frame=seen[0] if seen else "",
                             phrase_end_exclusive=seen[-1] + 1 if seen else "",
                             phrase_stable_frames=steady_counts.get(name, ""),
                             audio_lag_ms=lag, audio_similarity=sim,
                             minimum_ink_pixels=min((pixels[n].pixels for n in seen if n in pixels), default=""),
                             event_ids=" ".join(anchors)))
    csv_table(folder / master.with_suffix(".words.csv").name, rows)
    if max(drifts) > cfg.get("max_audio_lag_ms", 2.) or min(similarities) < cfg["min_audio_correlation"]:
        raise ValueError(f"Audio drift or mismatch: {max(drifts)} ms, {min(similarities)} correlation")
    foley, layers = {}, []
    report = paths["audio_build"] / "foley_report.json"
    if report.exists():
        foley = json.loads(report.read_text())
        for k, v in [("audio_mix", "mix"), ("timeline", "timeline"), ("audio_design", "design")]:
            if digest(paths[k]) != foley[v+"_sha256"]:
                raise ValueError(f"{k} changed after mix")
        layers = foley["events"]
        for layer in layers:
            e = events[layer["anchor"]]
            if layer["sample"] != round(e["frame"] / base_fps * foley["sample_rate"]):
                raise ValueError(f"Foley anchor mismatch: {layer}")
            if layer["contact"] and abs(layer["onset_ms"]) > 1:
                raise ValueError(f"Late transient {layer}")
    elif require_trace:
        raise FileNotFoundError(report)
    rows_event = []
    for name, e in sorted(events.items(), key=lambda item: item[1]["frame"]):
        sounds = [layer for layer in layers if layer["anchor"] == name]
        rows_event.append(dict(event=name, scene=e["sceneId"], cue=e.get("cue", ""), word=e.get("word", ""),
                               word_frame=e.get("word_frame", ""), frame=e["frame"], local=e["local"],
                               pose=e.get("pose", e.get("source_pose", "")), sec=round(e["sec"], 8),
                               lead_base_frames=e.get("lead", ""),
                               visual_delta_ms=round((e["sec"] - e["word_sec"])*1000, 3) if "word_sec" in e else "",
                               foley=" ".join(v["kind"] for v in sounds),
                               contact_offset_ms=max((abs(v["onset_ms"]) for v in sounds if v["contact"]), default="")))
    csv_table(folder / master.with_suffix(".events.csv").name, rows_event)
    levels = loudness(master)
    if levels["true_peak_dbtp"] > cfg["max_true_peak_db"]:
        raise ValueError(f"Peak guard exceeded: {levels}")
    if foley and abs(foley["lufs"] - levels["integrated_lufs"]) > .6:
        raise ValueError(f"Encoded loudness differs from the mix: {levels}")
    return {
        "takes": len(data["voice"]), "words": len(rows), "visible_words": len(displayed),
        "phrases": len(phrases), "measured_phrases": len(captured), "measured_boxes": len(boxes),
        "title_words": sum(phrases[name].role == "title" for name in displayed.values()),
        "expected_phrase_frames": len(expected), "measured_phrase_frames": sum(map(len, captured.values())),
        "fade_in_frames": sum(p.phase == "fade_in" for p in expected.values()),
        "stable_phrase_frames": sum(p.phase == "stable" for p in expected.values()),
        "fade_out_frames": sum(p.phase == "fade_out" for p in expected.values()),
        "min_stable_frames_per_phrase": min(steady_counts.values(), default=None),
        "max_opacity_error": max_opacity_error,
        "verified_ink_frames": len(pixels),
        "min_ink_pixels": min((v.pixels for v in pixels.values()), default=None),
        "min_luma_contrast": min((v.contrast for v in pixels.values()), default=None),
        "min_ink_overlap": min((v.overlap for v in pixels.values()), default=None),
        "max_audio_lag_ms": max(drifts), "min_word_window_correlation": min(similarities),
        "events": len(events), "direct_word_anchors": sum("word" in e for e in events.values()),
        "word_event_delta_ms_range": [fn(row["visual_delta_ms"] for row in rows_event
                                          if row["visual_delta_ms"] != "") for fn in (min, max)],
        "foley_layers": len(layers), "contact_transients": sum(v["contact"] for v in layers),
        "max_dry_contact_offset_ms": max((abs(v["onset_ms"]) for v in layers if v["contact"]), default=None),
        "decoded_levels": levels, "timeline_sha256": digest(paths["timeline"]),
        "caption_trace_sha256": trace_sha,
    }
