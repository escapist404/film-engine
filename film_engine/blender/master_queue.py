"""Schedule restartable Cycles frame ranges on the specified GPUs for any manifest."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from queue import Queue
import subprocess
import sys

ENGINE_BLENDER_DIR = Path(__file__).resolve().parent
ENGINE_ROOT = ENGINE_BLENDER_DIR.parents[1]

from film_engine.tools.render_spec import (  # noqa: E402
    act_plate_frames,
    add_render_args,
    checked_motion_profiles,
    motion_profiles_env,
    resolve_scene_selector,
    spec_from_args,
)


def blender_cmd(
    blender_bin: str,
    config_path: Path,
    act: int,
    first: int,
    last: int,
    *,
    width: int,
    height: int,
    fps: int,
    samples: int,
    out_dir: Path,
    threads: int = 6,
) -> list[str]:
    """Build the headless Blender invocation for a single frame range."""
    return [
        blender_bin,
        "-b",
        "--factory-startup",
        "-t",
        str(threads),
        "--python-exit-code",
        "1",
        "-P",
        str(ENGINE_BLENDER_DIR / "master.py"),
        "--",
        "--config",
        str(config_path),
        "--act",
        str(act),
        "--first",
        str(first),
        "--last",
        str(last),
        "--samples",
        str(samples),
        "--width",
        str(width),
        "--height",
        str(height),
        "--fps",
        str(fps),
        "--out-dir",
        str(out_dir),
    ]


def build_tasks(
    act_specs: list[str], pipeline: dict, fps: int, chunk_size: int
) -> list[tuple[int, int, int]]:
    """Expand scene selectors (index, ID, or selector:first:last) into render chunks."""
    if chunk_size < 1:
        raise ValueError("Chunk size must be positive")
    tasks: list[tuple[int, int, int]] = []
    intervals: dict[int, list[tuple[int, int]]] = {}
    specs = act_specs or [str(i) for i in range(len(pipeline["scenes"]))]
    for token in specs:
        act, first, last = resolve_scene_selector(pipeline, token)
        if first is None or last is None:
            first, last = 0, act_plate_frames(pipeline, act, fps) - 1
        if not 0 <= first <= last:
            raise ValueError(f"Invalid frame interval: {token}")
        if any(lo <= last and first <= hi for lo, hi in intervals.setdefault(act, [])):
            raise ValueError(f"Overlapping requests for the same frames: {token}")
        intervals[act].append((first, last))
        for lo in range(first, last + 1, chunk_size):
            tasks.append((act, lo, min(lo + chunk_size - 1, last)))
    return tasks


def archive_previous(plates: Path, dest: Path, tasks: list[tuple[int, int, int]]) -> int:
    """Move only requested PNGs. Check all destinations before touching any frame."""
    moves = []
    for act, lo, hi in tasks:
        for frame in range(lo, hi + 1):
            relative = Path(str(act)) / f"{frame:05}.png"
            source, backup = plates / relative, dest / relative
            if not source.is_file():
                continue
            if backup.exists() or backup.is_symlink():
                raise FileExistsError(f"Archive already contains {backup}. Resume without --archive-previous.")
            moves.append((source, backup))
    for directory in {backup.parent for _, backup in moves}:
        directory.mkdir(exist_ok=True, parents=True)
    for source, backup in moves:
        # An atomic hard link fails if another job won the same path or the
        # archive is on a different volume. In either case the source survives.
        os.link(source, backup)
        source.unlink()
    return len(moves)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument("--gpus", default="0", help="Comma-separated CUDA GPU indices")
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=int(os.getenv("WORKERS_PER_GPU", "2")),
        help="Concurrent Blender workers per GPU",
    )
    parser.add_argument("--chunk-size", type=int, default=60, help="Frames per Blender invocation")
    parser.add_argument(
        "--archive-previous", type=Path, metavar="DIR",
        help="Move selected old plates to DIR/<spec>/<act> before rendering. Omit on resume.",
    )
    parser.add_argument(
        "--acts",
        nargs="*",
        default=[],
        help="Scene indices/IDs or <id|idx>:first:last slices (default: all scenes)",
    )
    args = parser.parse_args()

    blender_bin = os.environ.get("BLENDER_BIN")
    if not blender_bin:
        raise RuntimeError("BLENDER_BIN environment variable is not set")

    pipeline, spec = spec_from_args(args)
    profiles = checked_motion_profiles(pipeline)
    if profiles is not None:
        os.environ[motion_profiles_env(pipeline)] = str(profiles)
    tasks = build_tasks(args.acts, pipeline, spec.fps, args.chunk_size)
    gpus = [int(g) for g in args.gpus.split(",") if g.strip()]
    if not gpus or args.workers_per_gpu < 1:
        parser.error("Choose at least one GPU and one worker")
    if args.archive_previous is not None:
        dest = args.archive_previous.resolve() / spec.tag
        moved = archive_previous(spec.plate_dir, dest, tasks)
        print(f"Archived {moved} selected frames in {dest}", flush=True)

    scenes_dir = pipeline["paths"].get("blender_dir", pipeline["root"] / "scenes" / "blender")
    logs = pipeline["root"] / ".cache" / "blender" / "logs" / spec.tag
    logs.mkdir(parents=True, exist_ok=True)
    extra_py = os.pathsep.join(
        p for p in (str(ENGINE_ROOT), str(scenes_dir), str(pipeline["root"]), os.environ.get("PYTHONPATH", "")) if p
    )
    slots: Queue[int] = Queue()
    for gpu in gpus * args.workers_per_gpu:
        slots.put(gpu)

    def job(task: tuple[int, int, int]) -> None:
        act, lo, hi = task
        gpu = slots.get()
        try:
            out_dir = spec.plate_dir / str(act)
            cmd = blender_cmd(
                blender_bin,
                pipeline["config_path"],
                act,
                lo,
                hi,
                width=spec.width,
                height=spec.height,
                fps=spec.fps,
                samples=spec.samples,
                out_dir=out_dir,
            )
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=str(gpu),
                PYTHONPATH=extra_py,
                OMP_NUM_THREADS="4",
                OPENBLAS_NUM_THREADS="1",
            )
            with (logs / f"{act}-{lo}-{hi}.log").open("w") as log:
                subprocess.run(cmd, cwd=scenes_dir, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            assert all((out_dir / f"{i:05}.png").stat().st_size > 200 for i in range(lo, hi + 1))
            print("OK", spec.tag, task, flush=True)
        finally:
            slots.put(gpu)

    with ThreadPoolExecutor(slots.qsize()) as pool:
        list(pool.map(job, tasks))


if __name__ == "__main__":
    main()
