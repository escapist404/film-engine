"""Verify decoded CFR timing, audio alignment, fades, and image continuity for any manifest."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess as sp
import sys

import numpy as np

from film_engine.tools.render_spec import (  # noqa: E402
    DEFAULT_CONFIG,
    act_starts,
    load_pipeline,
    resolve_dimensions,
    scale_frames,
    total_output_frames,
)
from film_engine.tools.word_audit import audit_words, digest  # noqa: E402


def dropout_area(before, current, after):
    """Fraction of the raster that becomes black for one frame between similar neighbours."""
    dark = (current <= 6) & (before >= 17) & (after >= 17)
    return float(np.mean(dark & (np.abs(before.astype(np.int16) - after) < 12)))


def periodic_dropouts(areas, fps):
    """Flag repeated one-frame losses, excluding cuts, moving edges and sustained fades."""
    # Require an isolated peak covering at least 0.5% of the image. Five
    # cycles distinguish an interleaved bad render stream from a single flash.
    peaks = {i for i in range(1, len(areas) - 1)
             if areas[i] >= .005 and max(areas[i - 1], areas[i + 1]) < areas[i] * .5}
    bad = set()
    for step in range(2, fps // 4 + 1):
        for i in peaks:
            run = range(i, i + 5 * step, step)
            if peaks.issuperset(run):
                bad.update(run)
    return sorted(bad)

CORRELATION_RATE = 8000


def probe(path: Path, *args: str) -> dict:
    return json.loads(sp.check_output(["ffprobe", "-v", "error", "-of", "json", *args, str(path)]))


def sound(path: Path) -> np.ndarray:
    raw = sp.check_output(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(CORRELATION_RATE), "-f", "f32le", "-"]
    )
    return np.frombuffer(raw, dtype="<f4")


def spans(indices) -> list[list[int]]:
    result: list[list[int]] = []
    for n in indices:
        if result and result[-1][1] == n - 1:
            result[-1][1] = n
        else:
            result.append([n, n])
    return result


def audio_checkpoints(duration_sec: float, sample_count: int) -> list[int]:
    """Compute evenly spaced 3-second audio correlation checkpoints across the timeline."""
    max_t = int(duration_sec) - 4
    if max_t < 1 or sample_count <= 0:
        return []
    if max_t == 1 or sample_count == 1:
        return [1]
    count = min(sample_count, max_t)
    return sorted({round(1 + i * (max_t - 1) / (count - 1)) for i in range(count)})


def earliest_allowed_dark_frame(pipeline: dict, fps: int, total_count: int) -> int:
    audit_cfg = pipeline.get("audit", {})
    scene_id = audit_cfg.get("dark_allowed_from_scene")
    if not scene_id:
        return total_count
    starts = act_starts(pipeline, fps)
    by_id = {s["id"]: i for i, s in enumerate(pipeline["scenes"])}
    if scene_id not in by_id:
        raise ValueError(f"Unknown dark_allowed_from_scene '{scene_id}'")
    offset = int(audit_cfg.get("dark_allowed_offset_frames") or 0)
    return starts[by_id[scene_id]] + scale_frames(offset, fps, pipeline["base_fps"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--require-trace", action="store_true", help="Require the matching compositor capture and Foley manifest")
    args = parser.parse_args()

    master = args.video
    pipeline = load_pipeline(config_path=args.config)
    canvas = (pipeline["canvas_w"], pipeline["canvas_h"])
    data = probe(
        master,
        "-show_entries",
        "stream=codec_name,width,height,profile,pix_fmt,color_space,color_transfer,color_primaries,avg_frame_rate,r_frame_rate,nb_frames,duration,start_time,bit_rate,channels,sample_rate:format=size,duration,bit_rate",
    )
    v, a = data["streams"]

    rate_frac = Fraction(v["avg_frame_rate"])
    if rate_frac.denominator != 1:
        raise AssertionError(f"Non-integer average frame rate: {v['avg_frame_rate']}")
    fps = args.fps or int(rate_frac)
    if args.width is not None or args.height is not None:
        exp_w, exp_h = resolve_dimensions(args.width, args.height, canvas=canvas)
    else:
        exp_w, exp_h = int(v["width"]), int(v["height"])
        if exp_w <= 0 or exp_h <= 0 or exp_w % 2 != 0 or exp_h % 2 != 0:
            raise AssertionError(f"Invalid stream dimensions: {exp_w}x{exp_h}")

    count = total_output_frames(pipeline, fps)
    assert (int(v["width"]), int(v["height"]), int(v["nb_frames"]), v["r_frame_rate"], v["avg_frame_rate"]) == (
        exp_w,
        exp_h,
        count,
        f"{fps}/1",
        f"{fps}/1",
    ), (v, exp_w, exp_h, count, fps)
    assert all(v[k] == "bt709" for k in ("color_space", "color_transfer", "color_primaries")), v
    assert int(a["sample_rate"]) == pipeline["audit"].get("sample_rate", 48000) and int(a["channels"]) == 2, a
    tol = max(0.025, 1.5 / fps)
    assert all(abs(float(t["duration"]) - count / fps) < tol and abs(float(t["start_time"])) < 0.001 for t in (v, a))

    packets = probe(master, "-select_streams", "v:0", "-show_entries", "stream=time_base:packet=pts")
    base = Fraction(packets["streams"][0]["time_base"])
    times = sorted(int(p["pts"]) for p in packets["packets"])
    assert len(times) == count and all(t * base == Fraction(n, fps) for n, t in enumerate(times))
    data["pts_verified"] = len(times)

    audit_cfg = pipeline.get("audit", {})
    min_corr = float(audit_cfg.get("min_audio_correlation", 0.98))
    sample_count = int(audit_cfg.get("audio_sample_count", 7))
    reference = sound(pipeline["paths"]["audio_mix"])
    actual = sound(master)
    data["audio_correlation"] = {}
    for t in audio_checkpoints(count / fps, sample_count):
        i, stop = t * CORRELATION_RATE, (t+3) * CORRELATION_RATE
        score = np.corrcoef(reference[i:stop], actual[i:stop])[0, 1]
        data["audio_correlation"][str(t)] = round(float(score), 5)
        assert score > min_corr, (t, score)

    probe_w = 320
    probe_h = max(2, round(probe_w * exp_h / exp_w / 2) * 2)
    dark = []
    diffs = []
    earlier = previous = None
    dropouts = np.zeros(count)
    proc = sp.Popen(
        [
            "ffmpeg", "-v", "error", "-xerror", "-threads", "8", "-i", str(master), "-an",
            "-vf", f"scale={probe_w}:{probe_h}:flags=fast_bilinear,format=gray", "-fps_mode", "passthrough",
            "-f", "rawvideo", "-",
        ],
        stdout=sp.PIPE,
    )
    assert proc.stdout is not None
    frame_bytes = probe_w * probe_h
    for i in range(count):
        buf = proc.stdout.read(frame_bytes)
        assert len(buf) == frame_bytes, i
        image = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
        if image.max() < 10:
            dark.append(i)
        if previous is not None:
            diffs.append(float(np.mean(np.abs(previous - image))))
        if earlier is not None:
            dropouts[i - 1] = dropout_area(earlier, previous, image)
        earlier, previous = previous, image
    assert not proc.stdout.read(1) and proc.wait() == 0

    earliest_dark = earliest_allowed_dark_frame(pipeline, fps, count)
    data["decoded_frames"] = count
    data["dark_frames"] = spans(dark)
    data["periodic_dropouts"] = periodic_dropouts(dropouts, fps)
    if data["periodic_dropouts"]:
        raise ValueError(f"Periodic black patches on output frames {data['periodic_dropouts']}")
    data["low_motion_250ms"] = [
        x for x in spans(i + 1 for i, d in enumerate(diffs) if d < 0.06) if x[1] - x[0] >= max(1, fps // 4)
    ]
    data["largest_luma_changes"] = {str(i + 1): round(diffs[i], 3) for i in np.argsort(diffs)[-12:][::-1]}
    assert not any(i < earliest_dark for i in dark), (earliest_dark, data["dark_frames"])

    data["sha256"] = digest(master)
    if pipeline.get("edit"):
        data["alignment"] = audit_words(pipeline, master, fps, data["sha256"], reference, actual,
                                        CORRELATION_RATE, args.require_trace)
    reports = pipeline["paths"]["audit_dir"]
    reports.mkdir(exist_ok=True)
    (reports / master.with_suffix(".audit.json").name).write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
