"""Resume missing Cycles ranges on a shared GPU host with free-VRAM gating."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess as sp
import sys
import time

ENGINE_BLENDER_DIR = Path(__file__).resolve().parent
ENGINE_ROOT = ENGINE_BLENDER_DIR.parents[1]

from film_engine.blender.master_queue import blender_cmd, build_tasks  # noqa: E402
from film_engine.tools.render_spec import add_render_args, spec_from_args  # noqa: E402


def missing_frames(plate_dir: Path, task: tuple[int, int, int]) -> list[int]:
    act, lo, hi = task
    return [n for n in range(lo, hi + 1) if not (plate_dir / str(act) / f"{n:05}.png").exists()]


def available_vram() -> dict[int, int]:
    rows = sp.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return {int(k): int(v) for k, v in (row.split(",") for row in rows.splitlines())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_render_args(parser)
    parser.add_argument("--gpus", default="0", help="Comma-separated CUDA GPU indices")
    parser.add_argument("--chunk-size", type=int, default=40)
    parser.add_argument("--max-per-gpu", type=int, default=2)
    parser.add_argument("--min-free-mb", type=int, default=22000)
    parser.add_argument("--reserve-mb", type=int, default=70000)
    parser.add_argument("--acts", nargs="*", default=[], help="Scene indices/IDs or <id|idx>:first:last slices")
    args = parser.parse_args()

    blender_bin = os.environ.get("BLENDER_BIN")
    if not blender_bin:
        raise RuntimeError("BLENDER_BIN environment variable is not set")

    pipeline, spec = spec_from_args(args)
    tasks = build_tasks(args.acts, pipeline, spec.fps, args.chunk_size)
    devices = [int(g) for g in args.gpus.split(",") if g.strip()]

    scenes_dir = pipeline["paths"].get("blender_dir", pipeline["root"] / "scenes" / "blender")
    extra_py = os.pathsep.join(
        p for p in (str(ENGINE_ROOT), str(scenes_dir), str(pipeline["root"]), os.environ.get("PYTHONPATH", "")) if p
    )
    logs = pipeline["root"] / ".cache" / "blender" / "logs" / "resume" / spec.tag
    logs.mkdir(parents=True, exist_ok=True)
    running: dict[sp.Popen, tuple[tuple[int, int, int], int]] = {}
    failed: Counter[tuple[int, int, int]] = Counter()

    while tasks or running:
        for proc, (task, gpu) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[proc]
            if missing_frames(spec.plate_dir, task):
                failed[task] += 1
                print("RETRY", gpu, task, proc.returncode, flush=True)
                if failed[task] > 5:
                    raise RuntimeError(task)
                tasks.append(task)
            else:
                print(time.strftime("%T"), "OK", gpu, task, flush=True)

        loads = Counter(gpu for _, gpu in running.values())
        memory = available_vram()
        for gpu in sorted(devices, key=lambda g: (loads[g], -memory[g])):
            while tasks and loads[gpu] < args.max_per_gpu and memory[gpu] > args.min_free_mb:
                if memory[gpu] + loads[gpu] * 8000 < args.reserve_mb:
                    break
                task = tasks.pop(0)
                todo = missing_frames(spec.plate_dir, task)
                if not todo:
                    continue
                act = task[0]
                log_file = logs / f"{act}-{task[1]}-{task[2]}-{failed[task]}.log"
                with log_file.open("w") as log:
                    cmd = blender_cmd(
                        blender_bin,
                        pipeline["config_path"],
                        act,
                        min(todo),
                        max(todo),
                        width=spec.width,
                        height=spec.height,
                        fps=spec.fps,
                        samples=spec.samples,
                        out_dir=spec.plate_dir / str(act),
                    )
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES=str(gpu),
                        PYTHONPATH=extra_py,
                        OMP_NUM_THREADS="4",
                        OPENBLAS_NUM_THREADS="1",
                    )
                    proc = sp.Popen(cmd, cwd=scenes_dir, env=env, stdout=log, stderr=sp.STDOUT)
                running[proc] = (task, gpu)
                loads[gpu] += 1
                memory[gpu] -= 9000
        if running or tasks:
            time.sleep(8)
    print("FINISHED", spec.tag, flush=True)


if __name__ == "__main__":
    main()
