"""Package verified native Blender frames as silent, seekable Remotion Studio clips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess as sp
import sys
import tempfile

from film_engine.tools.finish_master import read_png_size, sha256_file  # noqa: E402
from film_engine.tools.render_spec import (  # noqa: E402
    act_plate_frames, add_render_args, load_pipeline, resolve_scene_selector, spec_from_args,
)


def validate_movie(movie: Path, spec, count: int) -> None:
    raw = sp.check_output([
        "ffprobe", "-v", "error", "-count_frames", "-show_streams",
        "-of", "json", str(movie),
    ])
    stream, = json.loads(raw)["streams"]
    expected = {
        "codec_type": "video", "width": spec.width, "height": spec.height,
        "avg_frame_rate": f"{spec.fps}/1", "r_frame_rate": f"{spec.fps}/1",
        "nb_frames": str(count), "nb_read_frames": str(count),
        "pix_fmt": "yuv420p", "color_space": "bt709",
    }
    for key, value in expected.items():
        if stream.get(key) != value:
            raise ValueError(f"{movie} {key} expected {value}, got {stream.get(key)}")


def package_scene(pipeline: dict, spec, act: int, output: Path, crf: int) -> None:
    folder = spec.plate_dir / str(act)
    count = act_plate_frames(pipeline, act, spec.fps)
    target = (output / pipeline["scenes"][act]["plate"]).resolve()
    target.relative_to(output)
    if target.suffix != ".mp4":
        raise ValueError(f"Expected an MP4 path, got {target}")
    for index in range(count):
        png = folder / f"{index:05}.png"
        if read_png_size(png) != (spec.width, spec.height):
            raise ValueError(f"Unexpected size for {png}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temporary:
        movie = Path(temporary) / target.name
        sp.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror",
            "-framerate", str(spec.fps), "-start_number", "0", "-threads", "4",
            "-i", str(folder / "%05d.png"), "-frames:v", str(count), "-an",
            "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd,format=yuv420p",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-color_range", "tv", "-c:v", "libx264", "-threads", "6", "-preset", "fast",
            "-crf", str(crf), "-g", str(spec.fps), "-movflags", "+faststart", str(movie),
        ], check=True)
        validate_movie(movie, spec, count)
        movie.replace(target)
    print(sha256_file(target), target.name, count, spec.tag, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument("--acts", nargs="+", help="Whole scene IDs or indices. Default is all scenes.")
    parser.add_argument("--destination", type=Path, help="Override paths.plates_dir relative to public_dir")
    parser.add_argument("--crf", default=15, type=int)
    args = parser.parse_args()
    if args.fps is None:
        args.fps = load_pipeline(args.config)["base_fps"]
    pipeline, spec = spec_from_args(args)
    if spec.plate_mode != "png":
        parser.error("Packaging requires PNG source frames")
    if spec.fps != pipeline["base_fps"]:
        parser.error("Use the narration fps for Studio clips, or use PNG plates for native exports")
    public = pipeline["paths"]["public_dir"]
    output = (public / args.destination).resolve() if args.destination else pipeline["paths"]["plates_dir"]
    output.relative_to(public)
    acts = args.acts or [s["id"] for s in pipeline["scenes"]]
    indices = []
    for token in acts:
        index, lo, _ = resolve_scene_selector(pipeline, token)
        if lo is not None:
            parser.error("Use a whole scene for each Studio clip")
        if index not in indices:
            indices.append(index)
    for index in indices:
        package_scene(pipeline, spec, index, output, args.crf)


if __name__ == "__main__":
    main()
