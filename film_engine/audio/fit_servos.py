#!/usr/bin/env python3
"""Fit nonmusical motor noise to Blender's evaluated picture cameras.

Export each full plate with master.py's audit mode, naming the JSONL files
0.jsonl, 1.jsonl, etc. Run python audio/fit_servos.py --telemetry <folder>
after camera or arm edits. The published sound design is self-contained,
so mixing and verifying the cut do not need Blender or the raw telemetry.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

from film_engine.audio.foley import linear_travel  # noqa: E402
from film_engine.tools.render_spec import (DEFAULT_CONFIG, act_plate_frames, inverse_motion_time,  # noqa: E402
                                             load_pipeline, motion_knots, motion_time, resolve_events, shot_windows)


def clock_digest(project, events, design):
    """Bind fitted motion to this cut, independently of the voice waveform."""
    fps = project["base_fps"]
    scenes = [(s["id"], s["start_frame"], s["duration_frames"], s["lead_in_frames"],
               shot_windows(s, events, fps)) for s in project["scenes"]]
    # A caption-only cue can change without invalidating an arm fit.
    used = {spec[k] for spec in design["motors"].values()
            for k in ("anchor", "after", "until") if k in spec}
    used.update(e["anchor"] for e in design["events"] if "pan_arm" in e)
    used.update(e[key] for e in design["events"] if "emitter" in e or "point_m" in e
                for key in ("anchor", "until") if key in e)
    marks = {k: (v["frame"], v.get("pose")) for k, v in events.items()
             if "pose" in v or k in used or "outro" in v}
    drives = [{k: spec[k] for k in ("anchor", "until", "offset_s", "duration_s",
                                      "emitter", "origin_m", "stroke_m", "source_poses") if k in spec}
              for spec in design["events"] if "stroke_m" in spec]
    retimed = {events[d["anchor"]]["sceneId"] for d in drives if "source_poses" in d}
    clocks = [(s["id"], s["blender"].get("time_origin", 1), motion_knots(s, events))
              for s in project["scenes"] if s["id"] in retimed]
    payload = json.dumps([fps, scenes, marks, design["motors"], drives, clocks, design.get("axis_grids"),
                          project["audit"].get("motion_capture")], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def measure(poses, hz, pad_reach_ndc=0.):
    """Seven joint rates, finger separation rate and the evaluated view.

    Derivatives are local to a continuous camera interval. The last sample
    of the previous shot cannot create a fictitious movement after a cut.
    """
    q = np.array([p["q"] for p in poses], dtype=float)
    gap = np.array([p["gap_mm"] for p in poses], dtype=float)
    distance = np.array([p["distance_m"] for p in poses], dtype=float)
    pan = np.array([p["pan"] for p in poses], dtype=float)
    view = np.array([p["ndc"] for p in poses], dtype=float)
    if (len(q) < 2 or q.shape != (len(q), 7) or view.shape != (len(q), 3) or
            not np.all(np.isfinite(np.column_stack((q, gap, distance, pan, view)))) or
            np.any(distance <= 0.) or np.any(np.abs(pan) > 1.) or hz <= 0.):
        raise ValueError("Invalid joint, gripper or camera samples")
    rates = np.gradient(np.unwrap(q, axis=0), axis=0)*hz
    speed = np.linalg.norm(rates, axis=1)
    jaw = np.abs(np.gradient(gap))*hz
    # Ease the direct sound out as the wrist leaves the picture. Preserve
    # the arm at the edge while its pads are still inside the gate.
    # In a vertical macro shot the wrist can cross the top border while
    # the measured fingertip envelope remains in shot.
    x, y = view[:, 0], view[:, 1]
    outside = np.maximum.reduce([-x, x-1., -y, y-1.-pad_reach_ndc])
    fade = np.clip((outside-.04)/.20, 0., 1.)
    gain = np.where(view[:, 2] <= 0., 0., 1.-fade*fade*(3.-2.*fade))
    # Preserve the original five audit columns, then the seven signed rates
    # and the measured aperture. A joint reversal must pass through zero.
    return np.column_stack((speed, jaw, distance, pan, gain, rates, gap))


# Leave room for the quantization error of the serialized trajectory.
_FIT_TOL = np.array([.00394, .249, .000244, .000449, .000449, *([.00195]*7), .0099])


def _axis_samples(grid, values, phases):
    """Retain calibrated motor samples only when they still describe this take.

    A new duration or a faster gesture may invalidate the calibrated grid.
    In that case keep every measured axis sample. This also keeps the new
    drive independent of the listener position on subsequent camera edits.
    """
    phase = np.array(grid, float)
    if (phase.ndim != 1 or len(phase) < 2 or not np.all(np.isfinite(phase)) or
            phase[0] != 0 or np.any(np.diff(phase) <= 0)):
        raise ValueError("Invalid axis grid")
    phase /= phase[-1]
    axes = np.searchsorted(phases, phase-1e-8)
    if np.allclose(phases[axes], phase, rtol=0., atol=1e-8):
        columns = [0, 1, *range(5, 13)]
        motion = values[:, columns]
        error = PchipInterpolator(phases[axes], motion[axes])(phases) - motion
        if np.all(np.abs(error) <= _FIT_TOL[columns]):
            return axes
    return np.arange(len(values))


def compress(values, phases=None, *, axis_samples=None):
    """Retain stops and bound the actual PCHIP error at every picture sample."""
    u = np.linspace(0., 1., len(values)) if phases is None else np.asarray(phases)
    if len(u) != len(values) or u[0] != 0 or u[-1] != 1 or not np.all(np.diff(u) > 0):
        raise ValueError("Invalid motor sample phases")
    changing = np.any(np.diff(np.sign(values[:, [0, 1, 4, *range(5, 12)]]), axis=0), axis=1)
    keep = np.r_[True, changing] | np.r_[changing, True]
    if axis_samples is not None:
        keep[axis_samples] = True
    while True:
        knots = np.flatnonzero(keep)
        fit = PchipInterpolator(u[knots], values[knots])(u)
        error = np.max(np.abs(fit-values)/_FIT_TOL, axis=1)
        if np.max(error) <= 1.:
            break
        for a, b in zip(knots, knots[1:]):
            idx = a+np.argmax(error[a:b])
            if error[idx] > 1.:
                keep[idx] = True
    data = np.column_stack((u[keep], values[keep]))
    digits = (9, 4, 3, 5, 4, 4, *([5]*7), 4)
    return [[round(float(v), places) for v, places in zip(row, digits)]
            for row in data]


def fit_arm(rows, arm, source, events, fps, step, cuts=()):
    """One motor event per audible arm and camera, with no gaps at word cues."""
    if len(rows) < 2:
        return None
    values = measure([row["arms"][arm] for row in rows], fps/step,
                     source.get("pad_reach_ndc", 0.))
    active = np.flatnonzero(((values[:, 0] > .001) | (values[:, 1] > .05)) &
                            (values[:, 4] > 0.))
    if not len(active):
        return None
    a = max(int(active[0])-1, 0)
    b = min(int(active[-1])+1, len(rows))
    # No sample from the next camera is allowed at this half-open boundary.
    knots = np.vstack((values[a:b], values[min(b, len(values)-1)]))
    # The cut can fall between two telemetry ticks. Hold the nearest
    # in-shot value over that fraction only. Every measured point keeps
    # its original time, and the old and new perspectives never cross.
    times = np.array([r["frame"] for r in rows[a:b]] + [rows[b-1]["frame"]+step], float)
    before = [x for x in cuts if times[0]-step < x < times[0]]
    after = [x for x in cuts if times[-2] < x < times[-1]]
    phases = None
    if a == 0 and before:
        times = np.r_[max(before), times]
        knots = np.vstack((knots[0], knots))
    if b == len(rows) and after:
        times[-1] = min(after)
    duration = times[-1]-times[0]
    if before or after:
        phases = (times-times[0])/duration
    anchor = source["anchor"]
    offset = times[0]-events[anchor]["frame"]
    axes = None
    if source.get("axis_grid") is not None:
        if phases is None:
            phases = np.linspace(0., 1., len(knots))
        axes = _axis_samples(source["axis_grid"], knots, phases)
    layer = dict(anchor=anchor, kind="servo", arm=arm, camera=rows[a]["camera"],
                 offset_s=round(float(offset)/fps, 10), duration_s=round(float(duration)/fps, 10),
                 reference_dbfs=source["reference_dbfs"],
                 trajectory=compress(knots, phases, axis_samples=axes))
    if axes is not None and len(axes) < len(layer["trajectory"]):
        times = [row[0] for row in layer["trajectory"]]
        layer["axis_rows"] = np.searchsorted(times, phases[axes]-1e-8).tolist()
    # Naming the rig must not reroll an unchanged motor's bearing texture.
    if rows[a].get("view_name", layer["camera"]) != layer["camera"]:
        layer["texture_camera"] = rows[a]["view_name"]
    return layer


def listener_rows(rows, shots, start, settings):
    """Keep one sound perspective through each continuous optical move.

    The editorial view may change name twice while the same physical rig
    is in motion. Use its entry field as the fixed stereo aperture. Undo
    the optical zoom about the shifted principal point, keeping the motion
    of the camera and of each arm. Never derive range from apparent size.
    """
    result = list(rows)
    for shot in shots:
        if "drive" not in shot:
            continue
        lo, _, _, hi = shot["drive"]
        ticks = [i for i, r in enumerate(rows) if lo <= r["frame"]-start <= hi]
        if not ticks:
            raise ValueError(f"No samples for camera travel {shot['id']}")
        first = max(0, ticks[0]-1)
        body = rows[ticks[0]].get("camera_object")
        if not body or any(rows[i].get("camera_object") != body for i in ticks):
            raise ValueError(f"Missing or split camera during {shot['id']}")
        if rows[first].get("camera_object") != body:
            first = ticks[0]
        lens = rows[first]["lens_mm"]
        for i in ticks:
            row = rows[i]
            if row["lens_mm"] == lens:
                continue
            width, height = np.multiply(row["resolution"], row["pixel_aspect"])
            gate = height if (row["sensor_fit"] == "VERTICAL" or
                              row["sensor_fit"] == "AUTO" and width < height) else width
            cx = .5 - row["shift_x"]*gate/width
            cy = .5 - row["shift_y"]*gate/height
            ratio = lens/row["lens_mm"]
            arms = {}
            for name, pose in row["arms"].items():
                x, y, depth = pose["ndc"]
                x, y = cx+(x-cx)*ratio, cy+(y-cy)*ratio
                pan = (2*x-1)*settings["pan_scale"]
                limit = settings["pan_limit"]
                arms[name] = dict(pose, ndc=[x, y, depth], pan=max(-limit, min(pan, limit)))
            result[i] = dict(row, lens_mm=lens, arms=arms)
    return [dict(r, view_name=r["camera"], camera=r.get("camera_object", r["camera"])) for r in result]


def project_emitters(row, positions, settings):
    """Return the energy-weighted pan and range of one or more radiators.

    The sensor shift is expressed in units of the fitted sensor dimension.
    With a fixed perspective camera this reproduces world_to_camera_view.
    """
    world = np.asarray(row["camera_world"], float)
    delta = np.asarray(positions, float) - np.asarray(row["eye_m"], float)
    axes = world[:3, :3]
    xyz = delta @ (axes / np.linalg.norm(axes, axis=0))
    distance = np.linalg.norm(delta, axis=1)
    width, height = np.multiply(row["resolution"], row["pixel_aspect"])
    mode = row["sensor_fit"]
    vertical = mode == "VERTICAL" or (mode == "AUTO" and width < height)
    sensor = row["sensor_height_mm"] if mode == "VERTICAL" else row["sensor_width_mm"]
    if (min(width, height, sensor, row["lens_mm"]) <= 0 or not np.all(np.isfinite(xyz))
            or np.any(distance <= 0) or not np.allclose(world[:3, 3], row["eye_m"], atol=1.e-6)):
        raise ValueError(f"Invalid emitter projection at {row['frame']}")
    gate = height/width if vertical else 1.
    x = gate * (xyz[:, 0] * row["lens_mm"] / (sensor * np.maximum(-xyz[:, 2], .001))
                - row["shift_x"])
    limit = settings["pan_limit"]
    pan = np.clip(2*x*settings["pan_scale"], -limit, limit)
    # The out-of-shot machines are still in the same room. Keep a quiet
    # diffuse return even when the dolly moves in front of their tracks.
    direct = np.where(xyz[:, 2] < 0, 1.-.66*np.clip((abs(x)-.50)/.76, 0., 1.), .24)
    power = (direct / np.maximum(1., distance)**.58)**2
    return (float(np.average(pan, weights=power)), float(np.average(distance, weights=power)),
            float(np.sqrt(np.mean(power))*5**.58))


def guided_emitters(spec, phase, duration_s):
    """Moving structural radiation points, or the fixed mouth of a lined slot."""
    tag = spec["emitter"]
    if tag in ("bank_left", "bank_right"):
        side = -1. if tag == "bank_left" else 1.
        offset = 1.88*(1.-phase**3*(10.+phase*(-15.+6.*phase)))
        bays = [(.61, 1.91), (2.07, 1.56), (-.78, 2.82), (1.56, 3.08),
                (2.97, 2.55), (3.49, .99)]
        for theta in np.radians(np.linspace(-69., 69., 9)):
            x = .36+4.58*np.sin(theta)
            bays.append((x, 4.58*np.cos(theta)+.24+(.40 if x < -2.5 else 0.)))
        bays.extend([(-2.31+1.86*k, 5.95) for k in range(3)])
        return [(x, side*(y+offset), -.01505) for x, y in bays]

    displacement, _ = linear_travel(phase, spec["stroke_m"], duration_s)
    if tag == "slide":
        # atlas.build places the two slide ways at the shutter underside.
        return [(spec["origin_m"]+displacement, y, -.040) for y in (-1.982, 1.982)]
    if tag == "ram":
        # Both ram heads transmit pressure to the rising crosshead.
        return [(-1.40, y, spec["origin_m"]+displacement) for y in (-1.26, 1.26)]
    if tag == "slot":
        # 22 m-wide back wall. Integrate its fixed acoustic aperture
        # across the studio floor. The slab moves through this opening.
        return [(x, .753, -.688) for x in np.arange(-10.875, 11., .25)]
    raise ValueError(f"Unknown guide {tag}")


def fit_emitters(spec, events, rows, settings, scene, fps):
    """Sample every camera segment, keeping one continuous mechanical clock."""
    anchor = events[spec["anchor"]]["frame"]
    if spec["kind"] == "partition":
        # observatory.arrive gives the limits in native take poses. Refit
        # both ends before sampling the camera, including the lead-in.
        poses = spec["source_poses"]
        if len(poses) != 2 or not np.all(np.isfinite(poses)) or poses[0] >= poses[1]:
            raise ValueError("Invalid partition source interval")
        origin = scene["blender"].get("time_origin", 1)
        knots = motion_knots(scene, events)
        a, b = (scene["start_frame"] + inverse_motion_time(knots, p-origin) for p in poses)
        spec["offset_s"] = (a-anchor)/fps
        spec["duration_s"] = (b-a)/fps
    start = anchor + spec.get("offset_s", 0.)*fps
    end = (events[spec["until"]]["frame"] if "until" in spec
           else start + spec.get("duration_s", 0.)*fps)
    rolling = spec["kind"] == "roll"
    if rolling:
        # render_act4._ball_flight uses constant rolling resistance on each
        # flat surface. Its travel clock is the retimed take, not edit time.
        knots = motion_knots(scene, events)
        origin = motion_time(knots, start - scene["start_frame"])
        velocity = np.asarray(spec["velocity_m_s"], float)
        speed = np.linalg.norm(velocity)
        drag = spec["deceleration_m_s2"]
        if velocity.shape != (2,) or not np.all(np.isfinite([speed, drag])) or min(speed, drag) <= 0:
            raise ValueError(f"Invalid rolling emitter at {spec['anchor']}")
    frames = np.array([r["frame"] for r in rows])
    if start < frames[0] or end > frames[-1] or end < start:
        raise ValueError(f"Emitter outside the plate at {spec['anchor']}")
    segments = []
    for f in np.unique(np.r_[start, frames[(frames > start) & (frames < end)], end]):
        i = int(np.searchsorted(frames, f, side="right"))-1
        current = rows[i]
        phase = (f-start)/(end-start) if end > start else 0.
        points = ([spec["point_m"]] if "point_m" in spec
                  else guided_emitters(spec, phase, (end-start)/fps))
        if rolling:
            dt = (motion_time(knots, f - scene["start_frame"]) - origin) / fps
            dt = min(speed/drag, max(0., dt))
            points = np.array(points, dtype=float)
            points[0, :2] += velocity * (dt - .5*drag*dt**2/speed)
        sample = np.asarray(project_emitters(current, points, settings))
        if f != frames[i] and i+1 < len(rows) and current["camera"] == rows[i+1]["camera"]:
            other = project_emitters(rows[i+1], points, settings)
            sample += (other-sample)*((f-frames[i])/(frames[i+1]-frames[i]))
        if rolling:
            # Follow the moving screen position at the calibrated roll level.
            # The stationary scale reference belongs to the two machine banks.
            sample[2] = 1.
        if not segments or current["camera"] != segments[-1]["camera"]:
            segments.append(dict(camera=current["camera"], path=[]))
        segments[-1]["path"].append([round(float(phase), 9), *map(float, sample.round(5))])
    spec["pan"] = segments[0]["path"][0][1]
    if "peak_reference_m" in spec:
        spec["distance_m"] = segments[0]["path"][0][2]
    if end > start:
        spec["pan_end"] = segments[-1]["path"][-1][1]
        spec["views"] = segments


def fit_scene(project, scene, events, design, rows):
    fps, start = project["base_fps"], scene["start_frame"]
    f = np.array([row["frame"] for row in rows])
    first = start-scene["lead_in_frames"]
    count = act_plate_frames(project, scene["index"], fps)
    if (len(f) < 2 or not np.all(np.isfinite(f)) or abs(f[0]-first) > 1e-5 or
            f[-1] < first+count-1-1e-5):
        raise ValueError(f"Incomplete plate telemetry for {scene['id']}")
    step = float(np.median(np.diff(f)))
    if step <= 0 or step > 1.00001 or not np.allclose(np.diff(f), step, atol=1e-5):
        raise ValueError(f"Nonuniform telemetry for {scene['id']}")
    shots = shot_windows(scene, events, fps)
    cuts = {start + shot[k] for shot in shots if "drive" not in shot for k in ("lo", "hi")}
    assigned = {shot["arm"] for shot in shots}
    motors = {arm: spec for arm, spec in design["motors"].items()
              if events[spec["anchor"]]["sceneId"] == scene["id"]}
    if not assigned.issubset(motors):
        raise ValueError(f"Unassigned shot arms {assigned-set(motors)}")

    def subject(row):
        t = row["frame"]-start
        shot = next((s for s in shots if s["lo"] <= t < s["hi"]), None)
        camera = row["camera"]
        if shot and not camera.endswith("_"+shot["id"]):
            raise ValueError(f"Wrong camera {camera} for shot {shot['id']} at {row['frame']}")
        return shot["arm"] if shot else None

    layers = []
    subjects = [subject(row) for row in rows]
    rows = listener_rows(rows, shots, start, project["audit"]["motion_capture"])
    for arm, spec in motors.items():
        # Group eligible samples by the physical camera. An arm appearing
        # in a master and its continuous insert runs through both labels.
        master = arm not in assigned or spec.get("include_master")
        by_view = ((row["camera"] if target == arm or (target is None and master) else None,
                    row) for row, target in zip(rows, subjects))
        for camera, group in itertools.groupby(by_view, key=lambda entry: entry[0]):
            if camera is None:
                continue
            begin, end = start, start + scene["duration_frames"]
            if "after" in spec:
                begin = max(begin, events[spec["after"]]["frame"])
            if "until" in spec:
                end = min(end, events[spec["until"]]["frame"])
            samples = [r for _, r in group if begin <= r["frame"] < end]
            grid = design.get("axis_grids", {}).get(arm)
            layer = fit_arm(samples, arm, dict(spec, axis_grid=grid), events, fps, step, cuts)
            if layer:
                layers.append(layer)
    silent = set(motors)-{layer["arm"] for layer in layers}
    if silent:
        raise ValueError(f"No audible motion for designated arms {sorted(silent)}")
    # A touch follows its wrist at the instant of contact. A thrown object
    # and a fixed indicator retain their own independently placed positions.
    for spec in design["events"]:
        event = events[spec["anchor"]]
        if event["sceneId"] != scene["id"]:
            continue
        if "emitter" in spec or "point_m" in spec:
            fit_emitters(spec, events, rows, project["audit"]["motion_capture"], scene, fps)
        if spec["kind"] == "pad_set":
            # render_act0 compresses each pad by 0.2 mm, starting two source
            # frames before full grip. Edit time is not linear here.
            origin = scene["blender"].get("time_origin", 1)
            contact = inverse_motion_time(motion_knots(scene, events), event["pose"]-2-origin)
            spec["arrive_s"] = round((event["local"]-contact)/fps, 10)
        if "pan_arm" in spec:
            i = int(np.searchsorted(f, event["frame"], side="right")-1)
            if i < 0 or event["frame"] >= f[-1]+step:
                raise ValueError(f"Missing wrist position for {spec['anchor']}")
            j = min(i+1, len(rows)-1)
            if rows[i]["camera"] != rows[j]["camera"]:
                j = i
            wrists = [rows[k]["arms"][spec["pan_arm"]] for k in (i, j)]
            pan = [p["pan"] for p in wrists]
            position = round(float(np.interp(event["frame"], f[[i, j]], pan)), 4)
            if "peak_reference_m" in spec:
                ranges = [p["distance_m"] for p in wrists]
                spec["distance_m"] = round(float(np.interp(event["frame"], f[[i, j]], ranges)), 5)
            if "pan" in spec and spec["pan"] != position:
                # Older wrist contacts used their pan in the random key.
                # Preserve that texture when the picture is reframed.
                spec.setdefault("texture_seed", spec["pan"])
            spec["pan"] = position
    return layers


def fit(project, design, folder):
    timing = json.loads(project["paths"]["timeline"].read_text())
    events = resolve_events(project, timing)
    if events != timing["events"]:
        raise ValueError("Rebuild the picture timeline before fitting servo motion")
    design["events"] = [spec for spec in design["events"] if spec["kind"] != "servo"]
    hashes = {}
    for scene in project["scenes"]:
        path = folder / f"{scene['index']}.jsonl"
        raw = path.read_bytes()
        hashes[scene["id"]] = hashlib.sha256(raw).hexdigest()
        rows = [json.loads(line) for line in raw.splitlines()]
        layers = fit_scene(project, scene, events, design, rows)
        print(scene["id"], len(rows), "frames,", len(layers), "strokes,",
              sum(len(v["trajectory"]) for v in layers), "knots")
        design["events"].extend(layers)
    def start(spec):
        return (events[spec["anchor"]]["frame"]/project["base_fps"] +
                spec.get("offset_s", 0.) - spec.get("arrive_s", 0.))
    design["events"].sort(key=start)
    design["servo_fit"] = dict(clock_sha256=clock_digest(project, events, design), telemetry_sha256=hashes)
    return design


def encode(design):
    """Keep the calibrated events and the much larger measured arrays readable."""
    def compact(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(", ", ":"))
    def layer(spec):
        if "views" in spec:
            header = {k: v for k, v in spec.items() if k != "views"}
            views = []
            for segment in spec["views"]:
                path = segment["path"]
                lines = [", ".join(map(compact, path[i:i+4])) for i in range(0, len(path), 4)]
                camera = compact(segment["camera"])
                views.append('{"camera":'+camera+', "path":[\n          '+
                             ',\n          '.join(lines)+']}')
            return compact(header)[:-1]+',\n      "views":[\n        '+',\n        '.join(views)+']}'
        if "trajectory" not in spec:
            return compact(spec)
        header = {k: v for k, v in spec.items() if k != "trajectory"}
        rows = spec["trajectory"]
        lines = [", ".join(map(compact, rows[i:i+3])) for i in range(0, len(rows), 3)]
        return compact(header)[:-1]+',\n      "trajectory":['+',\n                    '.join(lines)+']}'
    head = {k: v for k, v in design.items() if k != "events"}
    out = "{\n"
    for key, obj in head.items():
        if isinstance(obj, dict):
            value = "{\n"+",\n".join(f'    "{k}": {compact(v)}' for k, v in obj.items())+"\n  }"
        else:
            value = compact(obj)
        out += f'  "{key}": {value},\n'
    out += '  "events": [\n    '+",\n    ".join(map(layer, design["events"]))+"\n  ]\n}\n"
    if json.loads(out) != design:
        raise ValueError("Sound design did not round trip")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="Default is the manifest's audio design")
    parser.add_argument("--check", action="store_true", help="Reject stale fitted trajectories")
    args = parser.parse_args()
    project = load_pipeline(args.config)
    path = project["paths"]["audio_design"]
    content = encode(fit(project, json.loads(path.read_text()), args.telemetry))
    target = args.output or path
    if args.check:
        if content != target.read_text():
            raise SystemExit(f"Stale fitted motions in {target}")
    else:
        target.write_text(content)
