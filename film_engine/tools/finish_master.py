"""Composite finished shot ranges while Cycles is running (or from MP4 plates), then encode."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess as sp
import sys
import time

from film_engine.tools.render_spec import (  # noqa: E402
    add_render_args,
    frame_dependencies,
    spec_from_args,
    total_output_frames,
)


def read_png_size(path: Path) -> tuple[int, int]:
    """Read width and height from a PNG IHDR header."""
    with path.open("rb") as stream:
        header = stream.read(24)
    if len(header) < 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
        raise ValueError(f"Not a valid PNG file: {path}")
    return int.from_bytes(header[16:20], "big"), int.from_bytes(header[20:24], "big")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clear_composite_cache(folder: Path) -> None:
    """Only invalidate generated sequence PNGs and their measured caption data."""
    for path in folder.glob("*.png"):
        if path.stem.isdecimal() and len(path.stem) >= 5:
            path.unlink()
    for path in (folder / ".captions").glob("*.json"):
        if all(k.isdecimal() for k in path.stem.split("-")):
            path.unlink()


def save_trace(pipeline: dict, spec) -> None:
    """Bind actual Remotion caption frames to this encoded movie for offline checks."""
    folder = spec.frames_dir / ".captions"
    if not folder.is_dir():
        return
    events = {}
    for path in sorted(folder.glob("*.json"), key=lambda p: p.stat().st_mtime_ns):
        for sample in json.loads(path.read_text(encoding="utf-8")):
            events[sample["frame"]] = sample
    if not events:
        return
    paths = pipeline["paths"]
    report = paths["audit_dir"] / spec.output_path.with_suffix(".captions.json").name
    report.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "movie_sha256": sha256_file(spec.output_path),
        "timeline_sha256": sha256_file(paths["timeline"]),
        "fps": spec.fps, "samples": [events[i] for i in sorted(events)],
    }
    report.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")
    print("Caption trace", len(events), report, flush=True)


def chunk_ready(plate_dir: Path, pipeline: dict, fps: int, lo: int, hi: int) -> bool:
    """Return True when every PNG plate frame required by [lo, hi] exists."""
    return all(
        (plate_dir / str(act) / f"{frame:05}.png").exists()
        for n in range(lo, hi + 1)
        for act, frame in frame_dependencies(pipeline, n, fps)
    )


def compose(
    pipeline: dict,
    spec,
    *,
    chunk_size: int,
    concurrency: int,
    poll_seconds: int,
) -> None:
    anim_dir = pipeline["paths"]["anim_dir"]
    count = total_output_frames(pipeline, spec.fps)
    if spec.plate_mode == "mp4":
        missing = [
            s["plate"]
            for s in pipeline["scenes"]
            if s.get("plate") and not (spec.plate_dir / s["plate"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing MP4 plates in {spec.plate_dir}: {missing}")

    pending = [(i, min(count - 1, i + chunk_size - 1)) for i in range(0, count, chunk_size)]
    while pending:
        for lo, hi in pending[:]:
            if spec.plate_mode == "png" and not chunk_ready(spec.plate_dir, pipeline, spec.fps, lo, hi):
                continue
            print("Compositing", spec.tag, lo, hi, flush=True)
            master_cjs = anim_dir / "master.cjs"
            if not master_cjs.is_file():
                master_cjs = Path(__file__).resolve().parents[1] / "remotion" / "master.cjs"
            cmd = [
                "node",
                str(master_cjs),
                "--anim-dir",
                str(anim_dir),
                "--config",
                str(pipeline["config_path"]),
                "--width",
                str(spec.width),
                "--height",
                str(spec.height),
                "--fps",
                str(spec.fps),
                "--plate-mode",
                spec.plate_mode,
                "--plate-dir",
                spec.plate_rel,
                "--out-dir",
                str(spec.frames_dir),
                "--concurrency",
                str(concurrency),
                f"{lo}:{hi}",
            ]
            for _ in range(3):
                if sp.call(cmd, cwd=anim_dir) == 0:
                    break
            else:
                raise RuntimeError((lo, hi))
            pending.remove((lo, hi))
        if pending:
            time.sleep(poll_seconds)


def encode(
    pipeline: dict,
    spec,
    *,
    crf: int | None,
    bitrate: str | None,
    audio_bitrate: str | None,
    preset: str,
) -> None:
    count = total_output_frames(pipeline, spec.fps)
    frames_dir = spec.frames_dir
    assert all((frames_dir / f"{n:05}.png").stat().st_size > 500 for n in range(count))

    png_w, png_h = read_png_size(frames_dir / "00000.png")
    vf_parts = []
    if (png_w, png_h) != (spec.width, spec.height):
        vf_parts.append(f"scale={spec.width}:{spec.height}:flags=lanczos+accurate_rnd")
    vf_parts.extend([
        "scale=out_color_matrix=bt709:out_range=tv:flags=lanczos+accurate_rnd",
        "format=yuv420p",
    ])

    rate_args = (
        ["-b:v", bitrate, "-maxrate", bitrate, "-bufsize", bitrate]
        if bitrate
        else ["-crf", str(16 if crf is None else crf)]
    )
    canvas = min(pipeline["canvas_w"], pipeline["canvas_h"])
    a_bitrate = audio_bitrate or ("320k" if min(spec.width, spec.height) >= canvas else "128k")
    rate = pipeline["audit"].get("sample_rate")

    spec.output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = frames_dir.parent / f"{spec.output_path.stem}.partial.mp4"
    mix_wav = pipeline["paths"]["audio_mix"]

    sp.run(
        [
            "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "warning",
            "-thread_queue_size", "128", "-framerate", str(spec.fps), "-threads", "8",
            "-t", f"{count / spec.fps:.9f}",
            "-i", str(frames_dir / "%05d.png"),
            "-i", str(mix_wav),
            "-map", "0:v", "-map", "1:a",
            "-vf", ",".join(vf_parts),
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-colorspace", "bt709", "-color_range", "tv",
            "-c:v", "libx264", "-threads", "0", "-preset", preset, "-profile:v", "high",
            *rate_args,
            "-g", str(spec.fps * 2),
            "-c:a", "aac", "-b:a", a_bitrate, *(["-ar", str(rate)] if rate else []),
            "-movflags", "+faststart",
            str(tmp),
        ],
        check=True,
    )
    sp.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(tmp), "-f", "null", "-"], check=True)
    info = json.loads(sp.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(tmp)]))
    v, a = info["streams"]
    assert (v["width"], v["height"], v["avg_frame_rate"], int(v["nb_frames"])) == (
        spec.width,
        spec.height,
        f"{spec.fps}/1",
        count,
    ), (v, spec)
    tol = max(0.025, 1.5 / spec.fps)
    assert abs(float(a["duration"]) - count / spec.fps) < tol, (a["duration"], count / spec.fps)
    tmp.replace(spec.output_path)
    save_trace(pipeline, spec)
    print("Verified", spec.output_path, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument("--chunk-size", type=int, default=240)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--poll-seconds", type=int, default=40)
    parser.add_argument("--crf", type=int, default=None, help="x264 CRF when --bitrate is unset (default: 16)")
    parser.add_argument("--bitrate", default=None, help="Target video bitrate, e.g. 95M")
    parser.add_argument("--audio-bitrate", default=None, help="AAC bitrate. 320k at canvas size or larger, 128k below.")
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--skip-encode", action="store_true")
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Invalidate composited PNGs and captions at this spec")
    args = parser.parse_args()

    pipeline, spec = spec_from_args(args)
    if args.refresh:
        if args.encode_only:
            parser.error("--refresh requires compositing")
        clear_composite_cache(spec.frames_dir)
    if not args.encode_only:
        compose(
            pipeline,
            spec,
            chunk_size=args.chunk_size,
            concurrency=args.concurrency,
            poll_seconds=args.poll_seconds,
        )
    if not args.skip_encode:
        encode(
            pipeline,
            spec,
            crf=args.crf,
            bitrate=args.bitrate,
            audio_bitrate=args.audio_bitrate,
            preset=args.preset,
        )


if __name__ == "__main__":
    main()
