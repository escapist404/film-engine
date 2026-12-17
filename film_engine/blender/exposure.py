"""Centred, delivery-time Cycles exposure for native and procedural animation.

Sample Python controllers before rendering. Cycles gets actual endpoint
transforms and topology-preserving shape keys instead of a single frozen
pose. Its kernel supports zoom but assumes a fixed film shift. Subdivide
only when that assumption would move the principal point visibly.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
import math
from pathlib import Path
import tempfile

import bpy
import numpy as np


def _channels(scene):
    """Use native evaluation for individual animated channels, not entire objects."""
    for obj in scene.objects:
        rotation = {"QUATERNION": "rotation_quaternion", "AXIS_ANGLE": "rotation_axis_angle"}
        motion = ("location", "scale", rotation.get(obj.rotation_mode, "rotation_euler"))
        owners = [(obj, motion)]
        if obj.type == "CAMERA":
            owners.append((obj.data, ("lens", "shift_x", "shift_y")))
        for owner, paths in owners:
            animation = owner.animation_data
            action = animation and animation.action
            native = {f.data_path for f in action.fcurves} if action else set()
            if animation:
                native.update(f.data_path for f in animation.drivers)
            for name in paths:
                if name not in native:
                    yield owner, name


def _read(owner, name):
    value = getattr(owner, name)
    return value if isinstance(value, float) else tuple(value)


def _vertices(obj):
    positions = np.empty(len(obj.data.vertices)*3, dtype=np.float32)
    obj.data.vertices.foreach_get('co', positions)
    return positions


@dataclass
class State:
    camera: object
    shift: tuple
    controls: tuple
    meshes: tuple


@contextmanager
def _locked_center(scene):
    """A cut has no physical trajectory. Keep the chosen view and moving props."""
    original = scene.camera
    data = original.data.copy()
    data.animation_data_clear()
    # A focus target can itself jump to a different set on a cut. Resolve
    # its axial distance at the same centre sample as the optical transform.
    dof = data.dof
    if dof.use_dof and dof.focus_object is not None:
        frame = original.matrix_world
        to_target = dof.focus_object.matrix_world.translation - frame.translation
        dof.focus_distance = abs(to_target.dot(frame.col[2].xyz.normalized()))
        dof.focus_object = None
    camera = bpy.data.objects.new("Exposure at cut", data)
    scene.collection.objects.link(camera)
    camera.matrix_world = original.matrix_world.copy()
    try:
        scene.camera = camera
        bpy.context.view_layer.update()
        yield
    finally:
        scene.camera = original
        bpy.data.objects.remove(camera, do_unlink=True)
        bpy.data.cameras.remove(data)
        bpy.context.view_layer.update()


@contextmanager
def _deformation(obj, positions, channels):
    """Direct mesh writes are not recognised as deformation by Cycles."""
    if obj.data.shape_keys:
        raise ValueError(f"Procedural mesh {obj.name} already has shape keys")
    try:
        obj.shape_key_add(name="Centre", from_mix=False)
        for name, index in (("Open", 0), ("Close", 2)):
            key = obj.shape_key_add(name=name, from_mix=False)
            key.data.foreach_set("co", positions[index])
            channels.append((key, "value", tuple(float(j == index) for j in range(3))))
        obj.data.update()
        yield
    finally:
        obj.shape_key_clear()
        obj.data.vertices.foreach_set("co", positions[1])
        obj.data.update()


@contextmanager
def _drive(scene, channels):
    """Replay a short-lived, precomputed sample set on the render graph."""
    if not channels:
        yield
        return
    center = scene.frame_current_final
    half = scene.render.motion_blur_shutter * .5
    seen = set()

    def apply(index):
        for owner, key, controls in channels:
            setattr(owner, key, controls[index])

    def sample(current, _graph=None):
        if current != scene:
            return
        offset = (current.frame_current_final-center) / half
        index = 0 if offset < -.5 else 2 if offset > .5 else 1
        apply(index)
        seen.add(index)

    handlers = bpy.app.handlers.frame_change_pre
    handlers.append(sample)
    try:
        yield
        if not {0, 2}.issubset(seen):
            raise RuntimeError(f"Missing Cycles motion samples at {center}: {seen}")
    finally:
        handlers.remove(sample)
        apply(1)


class Exposure:
    def __init__(self, scene, clock, rate, procedural, deforming=()):
        self.scene, self.clock, self.rate = scene, clock, rate
        cfg = clock.scene["blender"]
        self.angle = cfg.get("shutter_angle")
        if self.angle is not None:
            self.angle = float(self.angle)
            if not 0 <= self.angle <= 360:
                raise ValueError("Invalid shutter angle")
        self.half = (self.angle or 0.) / 720.
        self.tolerance = float(cfg.get("shift_tolerance_px", .25))
        if not math.isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("Film shift tolerance must be positive")
        events = [k.rsplit(".", 1)[-1] for k in clock.scene.get("cut_events", [])]
        events.extend(cfg.get("shutter_cuts", []))
        self.cuts = tuple((clock.events[key] + clock.scene["lead_in_frames"]) * rate
                          for key in events)
        self.controls = list(_channels(scene)) if procedural and self.angle else []
        self.deforming = tuple(deforming)

    def configure(self, i, parts=1):
        if self.angle is None:
            return
        r = self.scene.render
        r.use_motion_blur = bool(self.angle)
        if self.angle:
            half = self.half / parts
            lo = self.clock.source((i - half) / self.rate)
            hi = self.clock.source((i + half) / self.rate)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"Non-monotonic exposure at sample {i}")
            r.motion_blur_shutter = hi - lo

    def _read(self):
        cam = self.scene.camera
        return State(cam, (cam.data.shift_x, cam.data.shift_y),
                     tuple(_read(owner, key) for owner, key in self.controls),
                     tuple(_vertices(obj) for obj in self.deforming))

    def _window(self, i, pose, parts=1):
        """Resolve controller times on the output clock, then restore the centre."""
        half = self.half / parts
        cut = any(i-half < event <= i+half for event in self.cuts)
        if not self.angle or not self.controls:
            return cut, (), 1
        mid = self._read()
        try:
            pose(i-half)
            before = self._read()
            pose(i+half)
            after = self._read()
        finally:
            pose(i)
        if self.scene.camera != mid.camera:
            raise RuntimeError(f"Camera failed to reset at sample {i}")
        cut |= before.camera != mid.camera or after.camera != mid.camera
        # In horizontal sensor fit both shift coordinates use the frame width.
        radius = self.scene.render.resolution_x * max(
            math.dist(endpoint.shift, mid.shift) for endpoint in (before, after))
        count = 1 if cut else max(1, math.ceil(radius / self.tolerance))
        return cut, (before, mid, after), count

    @contextmanager
    def _integrate(self, window):
        cut, states, _ = window
        scene = self.scene
        with ExitStack() as stack:
            if cut:
                stack.enter_context(_locked_center(scene))
            if states:
                data = zip(*(s.controls for s in states))
                channels = [(owner, key, values) for (owner, key), values in zip(self.controls, data)
                            if values[0] != values[1] or values[1] != values[2]]
                for obj, positions in zip(self.deforming, zip(*(s.meshes for s in states))):
                    if any(not np.array_equal(x, positions[1]) for x in positions):
                        stack.enter_context(_deformation(obj, positions, channels))
                bpy.context.view_layer.update()
                stack.enter_context(_drive(scene, channels))
            yield
        if states:
            bpy.context.view_layer.update()

    def _render_one(self, window, path):
        with self._integrate(window):
            self.scene.render.filepath = str(path)
            bpy.ops.render.render(write_still=True)

    def render(self, i, pose, path):
        window = self._window(i, pose)
        parts = window[2]
        if parts == 1:
            self._render_one(window, path)
            return
        # Shift isn't part of the Cycles perspective-motion interpolation.
        # Integrate disjoint physical sub-exposures in scene-linear light,
        # applying the view transform only on the final PNG.
        settings = self.scene.render.image_settings
        cycles = self.scene.cycles
        fmt, depth, spp, seed = settings.file_format, settings.color_depth, cycles.samples, cycles.seed
        total = None
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            raw = Path(temp) / "linear.exr"
            try:
                settings.file_format = "OPEN_EXR"
                settings.color_depth = "32"
                cycles.samples = math.ceil(spp / parts)
                for number in range(parts):
                    t = i + self.half * ((2*number + 1)/parts - 1)
                    pose(t)
                    self.configure(t, parts)
                    cycles.seed = (seed + number) % (2**31)
                    self._render_one(self._window(t, pose, parts), raw)
                    image = bpy.data.images.load(str(raw), check_existing=False)
                    try:
                        pixels = np.empty(len(image.pixels), dtype=np.float32)
                        image.pixels.foreach_get(pixels)
                        total = pixels if total is None else total + pixels
                    finally:
                        bpy.data.images.remove(image)
            finally:
                settings.file_format, settings.color_depth = fmt, depth
                cycles.samples, cycles.seed = spp, seed
                pose(i)
                self.configure(i)
            combined = bpy.data.images.load(str(raw), check_existing=False)
            try:
                combined.pixels.foreach_set(total / parts)
                combined.save_render(str(path), scene=self.scene)
            finally:
                bpy.data.images.remove(combined)

    def audit(self, i, pose):
        if not self.angle:
            return
        scene = self.scene
        eye, lens = scene.camera.matrix_world.copy(), scene.camera.data.lens
        cut, states, count = self._window(i, pose)
        if cut:
            print("[EXPOSURE] isolated cut", i, scene.camera.name, flush=True)
        for state in states:
            for (owner, name), value in zip(self.controls, state.controls):
                if not all(math.isfinite(v) for v in ((value,) if isinstance(value, float) else value)):
                    raise ValueError(f"Invalid {owner.name}.{name} at sample {i}")
            for points in state.meshes:
                if not np.isfinite(points).all():
                    raise ValueError(f"Invalid deformation at sample {i}")
        if scene.camera.data.lens != lens or any(
                abs(v) > 1.e-6 for row in eye-scene.camera.matrix_world for v in row):
            raise RuntimeError(f"Camera drift after exposure at {i}")

