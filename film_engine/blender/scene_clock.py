"""Shared, zero-based shot clock for Cycles, including standalone look development."""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from film_engine.tools.render_spec import (  # noqa: E402
    DEFAULT_CONFIG, find_project_config, load_pipeline, motion_knots, motion_time, resolve_events,
)


@dataclass(frozen=True)
class SceneClock:
    fps: int
    duration: int
    events: dict
    knots: list
    scene: dict
    pipeline: dict

    @property
    def poses(self):
        """Source keys, including measured contacts that need no retime knot."""
        keys = dict(self.scene["edit"].get("keys", {}))
        keys.update({k: v["pose"] for k, v in self.scene["edit"]["events"].items() if "pose" in v})
        for name, row in self.scene.get("contacts", {}).items():
            if name in keys:
                raise ValueError(f"Ambiguous source key {name} in {self.scene['id']}")
            keys[name] = row["source_pose"]
        return SimpleNamespace(**keys)

    @property
    def scene_options(self):
        """Native take size for standalone Blender, overridden by the master renderer."""
        origin = self.scene["blender"].get("time_origin", 1)
        tail = 0 if self.scene["hold_end"] else self.scene["exit_overlap"]
        source_duration = self.scene["edit"].get("source_duration_frames", self.duration)
        return dict(fps=self.fps, res_x=self.pipeline["canvas_w"], res_y=self.pipeline["canvas_h"],
                    frame_start=origin, frame_end=origin + source_duration + tail - 1)

    def source(self, plate_time: float) -> float:
        """Return a native Blender sample, including handles and the take's time origin."""
        lead = self.scene["lead_in_frames"]
        origin = self.scene["blender"].get("time_origin", 1)
        return motion_time(self.knots, plate_time - lead) + lead + origin

    def pose(self, name: str) -> float:
        """Native key for embedded scene animation, independent of the pre-roll."""
        return motion_time(self.knots, self.events[name]) + self.scene["blender"].get("time_origin", 1)


def scene_clock(scene_id: str, config=None) -> SceneClock:
    config = Path(config).resolve() if config else find_project_config()
    pipeline = load_pipeline(config)
    scene = next(s for s in pipeline["scenes"] if s["id"] == scene_id)
    timeline = json.loads(pipeline["paths"]["timeline"].read_text(encoding="utf-8")) if pipeline["edit"] else {}
    events = resolve_events(pipeline, timeline)
    if events != timeline.get("events", {}):
        raise ValueError("Edit changed since voice render. Rebuild the timeline and Foley before rendering.")
    local = {k.split(".", 1)[1]: v["local"] for k, v in events.items() if v["sceneId"] == scene_id}
    return SceneClock(pipeline["base_fps"], scene["duration_frames"], local,
                      motion_knots(scene, events), scene, pipeline)
