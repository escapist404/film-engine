"""Run native audits, sample the retimed camera and render approved look-development ranges."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import subprocess
import sys

from film_engine.blender.master_queue import ENGINE_BLENDER_DIR, ENGINE_ROOT, blender_cmd  # noqa: E402
from film_engine.tools.render_spec import (  # noqa: E402
    act_plate_frames, add_render_args, checked_motion_profiles, motion_profiles_env,
    resolve_events, resolve_scene_selector, scale_frames, shot_windows, spec_from_args,
)


def picks(scene, events, total, fps, base_rate):
    """Use the same take at both ends of every rendered frame interval."""
    samples = {0, total - 1}
    for window in shot_windows(scene, events, base_rate):
        a, b = window["lo"], window["hi"]
        for t in (a, (a+b)/2, b):
            tick = scale_frames(t + scene["lead_in_frames"], fps, base_rate)
            samples.update(n for n in (tick-1, tick) if 0 <= n < total)
    chosen = set(scene["edit"].get("preview", []))
    for name, event in events.items():
        if event["sceneId"] != scene["id"] or (chosen and name.split(".", 1)[1] not in chosen):
            continue
        i = scale_frames(event["local"] + scene["lead_in_frames"], fps, base_rate)
        if 0 <= i < total:
            samples.add(i)
    return sorted(samples)


def collect_motion(base: Path, index: int, expected: int) -> Path:
    """Publish only complete per-scene measurements for the Foley fitter."""
    source = base / str(index) / "motion.jsonl"
    with source.open(encoding="utf-8") as stream:
        ticks = [float(json.loads(line)["frame"]) for line in stream]
    if len(ticks) != expected or not all(a < b for a, b in zip(ticks, ticks[1:])):
        raise ValueError(f"Incomplete or unordered motion capture in {source}")
    destination = base / "telemetry" / f"{index}.jsonl"
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix(".part")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument("--acts", nargs="+", required=True, help="Scene indices or IDs")
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--review-dir", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--preview-only", action="store_true", help="Use after the same revision passed audit")
    parser.add_argument("--frames", type=int, nargs="+", help="Optional 0-based plate frame override for one act")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    if (args.frames and len(args.acts) != 1) or (args.preview_only and args.audit_only):
        parser.error("Frame overrides need one act. Pick at most one of audit-only and preview-only.")
    pipeline, spec = spec_from_args(args)
    profiles = checked_motion_profiles(pipeline)
    if profiles is not None:
        os.environ[motion_profiles_env(pipeline)] = str(profiles)
    timeline = json.loads(pipeline["paths"]["timeline"].read_text(encoding="utf-8"))
    events = resolve_events(pipeline, timeline)
    if events != timeline.get("events", {}):
        raise ValueError("Stale edit. Regenerate audio before checking frames.")
    base = (args.review_dir or (spec.frames_dir.parent / "previews")).resolve()
    base.mkdir(parents=True, exist_ok=True)
    indices = list(dict.fromkeys(resolve_scene_selector(pipeline, token)[0] for token in args.acts))
    slots = Queue()
    for gpu in args.gpus.split(","):
        slots.put(str(int(gpu)))
    scenes_dir = pipeline["paths"].get("blender_dir", pipeline["root"] / "scenes" / "blender")
    extra_py = os.pathsep.join(
        p for p in (str(ENGINE_ROOT), str(scenes_dir), str(pipeline["root"]), os.environ.get("PYTHONPATH", "")) if p
    )

    binary = os.environ["BLENDER_BIN"]

    def inspect(index):
        scene = pipeline["scenes"][index]
        total = act_plate_frames(pipeline, index, spec.fps)
        directory = base / str(index)
        directory.mkdir(exist_ok=True)
        frames = args.frames or picks(scene, events, total, spec.fps, pipeline["base_fps"])
        if not frames or not all(0 <= f < total for f in frames):
            raise ValueError(f"Invalid frame list {frames} for {scene['id']}")
        gpu = slots.get()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, FILM_CONFIG=str(pipeline["config_path"]),
                   TEASER_CONFIG=str(pipeline["config_path"]), PYTHONPATH=extra_py,
                   OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1")

        def run(stage, command):
            log = directory / f"{stage}.log"
            print(stage, scene["id"], "GPU", gpu, log, flush=True)
            with log.open("w") as stream:
                process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, cwd=scenes_dir)
            if process.returncode:
                raise RuntimeError(f"{log}\n" + log.read_text(errors="replace")[-1800:])

        try:
            common = blender_cmd(binary, pipeline["config_path"], index, 0, total - 1,
                                 width=spec.width, height=spec.height, fps=spec.fps,
                                 samples=spec.samples, out_dir=directory, threads=args.threads)
            if not args.preview_only:
                capture = bool(pipeline["audit"].get("motion_capture"))
                motion = directory / "motion.jsonl"
                previous = motion.stat() if capture and motion.exists() else None
                entry = scenes_dir / (scene["blender"]["module"] + ".py")
                run("physics", [binary, "-b", "--factory-startup", "-t", str(args.threads),
                                "--python-exit-code", "1", "-P", str(entry), "--",
                                "--audit_only", "--out_dir", str(directory), "--samples", str(spec.samples)])
                run("sampling", [*common, "--audit-only"])
                if capture:
                    if previous is not None and motion.stat() == previous:
                        raise ValueError(f"Sampling did not refresh {motion}")
                    print("Motion", collect_motion(base, index, total), flush=True)
            if not args.audit_only:
                for f in frames:
                    (directory / f"{f:05}.png").unlink(missing_ok=True)
                run("preview", [*common, "--preview-frames", *map(str, frames)])
                for f in frames:
                    path = directory / f"{f:05}.png"
                    if not path.is_file() or path.stat().st_size < 200:
                        raise RuntimeError(f"Missing preview: {path}")
            print("PASS", scene["id"], "frames", frames if not args.audit_only else "audit", flush=True)
        finally:
            slots.put(gpu)

    failed = []
    with ThreadPoolExecutor(slots.qsize()) as pool:
        jobs = {pool.submit(inspect, i): i for i in indices}
        for work in as_completed(jobs):
            if work.exception():
                print(work.exception(), flush=True)
                failed.append(jobs[work])
    if failed:
        sys.exit(f"Check failed in {failed}")


if __name__ == "__main__":
    main()
