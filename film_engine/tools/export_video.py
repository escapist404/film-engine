"""Export any target resolution and frame rate from an existing rendered master video."""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess as sp
import sys

from film_engine.tools.render_spec import (  # noqa: E402
    DEFAULT_CONFIG,
    default_output_name,
    load_pipeline,
    resolve_dimensions,
    scale_frames,
)


def probe_video(path: Path) -> dict:
    info = json.loads(
        sp.check_output(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams", "-of", "json", str(path)],
            text=True,
        )
    )
    return info["streams"][0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Input master MP4 path")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to pipeline.json manifest")
    parser.add_argument("--width", type=int, default=None, help="Target width (even; derived from --height if omitted)")
    parser.add_argument("--height", type=int, default=None, help="Target height (even; derived from --width if omitted)")
    parser.add_argument("--fps", type=int, default=None, help="Target fps (default: match source)")
    parser.add_argument("--crf", type=int, default=18, help="x264 CRF quality (default: 18)")
    parser.add_argument("--preset", default="medium")
    parser.add_argument("--audio-bitrate", default=None, help="AAC bitrate. Copy at canvas size or larger, 128k below.")
    parser.add_argument("--output", type=Path, default=None, help="Output MP4 path (default: output_dir/<project>_<spec>.mp4)")
    args = parser.parse_args()

    pipeline = load_pipeline(config_path=args.config)
    canvas = (pipeline["canvas_w"], pipeline["canvas_h"])
    src_stream = probe_video(args.source)
    if args.width is None and args.height is None:
        width, height = int(src_stream["width"]), int(src_stream["height"])
    else:
        width, height = resolve_dimensions(args.width, args.height, canvas=canvas)

    source_rate = Fraction(src_stream["avg_frame_rate"])
    fps = round(source_rate) if args.fps is None else args.fps
    if fps <= 0:
        parser.error("Specify a positive output frame rate")
    duration = None
    if "duration_ts" in src_stream:
        duration = int(src_stream["duration_ts"]) * Fraction(src_stream["time_base"])
    elif "nb_frames" in src_stream and source_rate > 0:
        duration = int(src_stream["nb_frames"]) / source_rate
    output = args.output or (pipeline["paths"]["output_dir"] / default_output_name(pipeline, width, height, fps))
    if not output.is_absolute():
        output = (pipeline["root"] / output).resolve()
    if output.resolve() == args.source.resolve():
        parser.error("Choose a separate --output to preserve the source master")
    output.parent.mkdir(parents=True, exist_ok=True)

    audio_args = ["-c:a", "copy"]
    if args.audio_bitrate or min(width, height) < min(canvas):
        audio_args = ["-c:a", "aac", "-b:a", args.audio_bitrate or "128k"]
        if pipeline["audit"].get("sample_rate"):
            audio_args += ["-ar", str(pipeline["audit"]["sample_rate"])]
        if duration is not None:
            # Decoding a final AAC packet can expose padding after the program.
            audio_args += ["-af", f"atrim=duration={float(duration):.9f}"]
    vf = f"fps={fps}:round=near,scale={width}:{height}:flags=lanczos+accurate_rnd,setsar=1"
    tmp = output.with_suffix(".partial.mp4")

    sp.run(
        [
            "ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "warning",
            "-i", str(args.source),
            "-vf", vf,
            "-color_primaries", "bt709", "-color_trc", "bt709",
            "-colorspace", "bt709", "-color_range", "tv",
            "-c:v", "libx264", "-preset", args.preset, "-crf", str(args.crf),
            "-pix_fmt", "yuv420p",
            *audio_args,
            "-movflags", "+faststart",
            str(tmp),
        ],
        check=True,
    )
    out_stream = probe_video(tmp)
    assert (int(out_stream["width"]), int(out_stream["height"]), out_stream["avg_frame_rate"]) == (
        width,
        height,
        f"{fps}/1",
    ), out_stream
    if duration is not None:
        expected = scale_frames(duration.numerator, fps, duration.denominator)
        if int(out_stream["nb_frames"]) != expected:
            raise ValueError(f"Decoded rate conversion yielded {out_stream['nb_frames']} frames, expected {expected}")
    tmp.replace(output)
    print(f"Exported {output} ({width}x{height} @ {fps} fps)")


if __name__ == "__main__":
    main()
