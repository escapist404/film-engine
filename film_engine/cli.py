#!/usr/bin/env python3
"""Unified CLI entrypoint for film-engine."""
from __future__ import annotations

import runpy
import sys

COMMANDS: dict[str, tuple[str, list[str]]] = {
    "init": ("film_engine.tools.scaffold", []),
    "verify": ("film_engine.tools.assets", ["verify"]),
    "audit": ("film_engine.tools.assets", ["audit"]),
    "clean": ("film_engine.tools.assets", ["clean"]),
    "pin": ("film_engine.tools.assets", ["pin"]),
    "check": ("film_engine.tools.teaser", ["check"]),
    "teaser": ("film_engine.tools.teaser", []),
    "storyboard": ("film_engine.tools.storyboard", []),
    "voice": ("film_engine.audio.generate_voice", []),
    "mix": ("film_engine.audio.mix", []),
    "fit-servos": ("film_engine.audio.fit_servos", []),
    "render-queue": ("film_engine.blender.master_queue", []),
    "resume": ("film_engine.blender.resume_master", []),
    "preview": ("film_engine.tools.preview_shots", []),
    "studio-plates": ("film_engine.tools.studio_plates", []),
    "finish": ("film_engine.tools.finish_master", []),
    "export": ("film_engine.tools.export_video", []),
    "audit-master": ("film_engine.tools.audit_master", []),
    "audit-foley": ("film_engine.tools.audit_foley", []),
    "compare": ("film_engine.tools.compare_shots", []),
    "review-board": ("film_engine.tools.review_board", []),
    "review-tracks": ("film_engine.tools.review_tracks", []),
}


def _forward_teaser_check(rest: list[str]) -> list[str]:
    """Allow `film-engine check --config <path> ...` even though teaser expects --config before action."""
    pre: list[str] = []
    post: list[str] = []
    i = 0
    while i < len(rest):
        arg = rest[i]
        if arg == "--config" and i + 1 < len(rest):
            pre.extend(["--config", rest[i + 1]])
            i += 2
        elif arg.startswith("--config="):
            pre.append(arg)
            i += 1
        else:
            post.append(arg)
            i += 1
    return [*pre, "check", *post]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        names = ", ".join(COMMANDS)
        print(f"Usage: film-engine <command> [args...]\n\nCommands:\n  {names}")
        return 0
    cmd, rest = args[0], args[1:]
    if cmd not in COMMANDS:
        sys.stderr.write(f"Unknown command {cmd!r}. Available: {', '.join(COMMANDS)}\n")
        return 2
    module_name, prefix = COMMANDS[cmd]
    forwarded = _forward_teaser_check(rest) if cmd == "check" else [*prefix, *rest]
    sys.argv = [f"film-engine {cmd}", *forwarded]
    runpy.run_module(module_name, run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
