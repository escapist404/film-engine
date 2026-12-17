"""Coverage cuts and continuous camera moves on the local narration clock."""
import math

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def _center(obj):
    if obj.type == "EMPTY":
        return obj.matrix_world.translation
    return obj.matrix_world @ (sum((Vector(v) for v in obj.bound_box), Vector()) / 8)


def _pose(shot, frame):
    """Orbit on the audience side of the bench, then lock off for contact."""
    a, b = shot["from"], shot["to"]
    lock = shot["drive"][1] if "drive" in shot else shot["lo"] + (shot["hi"] - shot["lo"])*shot["settle"]
    u = _ramp(frame, shot["lo"], lock)

    def mix(key):
        return a[key] + u * (b[key] - a[key])

    yaw = math.radians(mix("yaw_deg"))
    el = math.radians(mix("elevation_deg"))
    back = Vector((math.sin(yaw) * math.cos(el), -math.cos(yaw) * math.cos(el), math.sin(el)))
    aim = Vector(a["aim_m"]).lerp(Vector(b["aim_m"]), u)
    return aim, back, mix("width_m")


def _ramp(x, lo, hi):
    u = min(1., max(0., (x-lo) / (hi-lo)))
    return u**3 * (10 + u * (-15 + 6*u))


def _angles(back):
    return math.atan2(back.x, -back.y), math.atan2(back.z, math.hypot(back.x, back.y))


def _direction(yaw, elevation):
    return Vector((math.sin(yaw) * math.cos(elevation),
                   -math.cos(yaw) * math.cos(elevation), math.sin(elevation)))


def _zoom_aim(base, aim, lens, u):
    """Pan and tilt around a fixed entrance pupil. Keep the original sensor shift.

    Move the subject from its evaluated wide-screen coordinate to the optical
    crop centre in image space. Solve the two gimbal angles for that same world
    point at the new focal length. No plate rescaling, blending or roll.
    """
    frame = base.matrix_world
    v = frame.inverted() @ aim
    if v.z >= -base.data.clip_start:
        raise ValueError("Zoom pivot is behind the camera")
    sensor = base.data.sensor_width
    x = (base.data.lens * v.x / -v.z * (1-u) + u*sensor*base.data.shift_x) / lens
    y = (base.data.lens * v.y / -v.z * (1-u) + u*sensor*base.data.shift_y) / lens
    yaw, el = _angles(frame.translation - aim)
    pitch = math.atan(y) + math.asin(math.sin(el)*math.sqrt(1 + x*x/(1+y*y)))
    yaw += math.atan2(x, math.cos(pitch) + y*math.sin(pitch))
    return frame.translation, _direction(yaw, pitch)


def _travel(base, camera, anchor, shot, frame):
    """Evaluate one path across the lead, close view, contact hold and tail."""
    begin, lock, release, end = shot["drive"]
    zoom = shot["travel"]["mode"] == "zoom"
    u = _ramp(frame, begin, lock if zoom else shot["lo"]) * (1-_ramp(frame, release, end))
    src, dst = base.data, camera.data
    # Logarithmic zoom keeps the fractional change of magnification bounded.
    dst.lens = src.lens * (shot["lens_mm"]/src.lens) ** u
    dst.shift_x, dst.shift_y = src.shift_x, src.shift_y
    if zoom:
        aim = _center(anchor) + Vector(shot["travel"]["aim_m"])
        eye, back = _zoom_aim(base, aim, dst.lens, u)
    else:
        offset, direction, width = _pose(shot, frame)
        aim = _center(anchor) + offset
        delta = base.matrix_world.translation - aim
        front = base.matrix_world.col[2].xyz
        # Swing the carriage on a physical arc. Point the gimbal independently
        # to retain the original framing and rate at both ends.
        stop = _angles(direction)

        def swing(start):
            return _direction(*(a + u*(b-a) for a, b in zip(_angles(start), stop)))

        reach = width * shot["lens_mm"] / src.sensor_width
        eye = aim + swing(delta) * (delta.length*(1-u) + reach*u)
        back = swing(front)
    camera.location = eye
    camera.rotation_quaternion = (-back).to_track_quat("-Z", "Y")

    # Pinhole takes stay pinhole. On a real lens interpolate relative
    # pupil size and dioptres, including any live native focus target.
    a, b = src.dof, dst.dof
    b.use_dof = a.use_dof
    focus = back.dot(eye - aim)
    if a.use_dof:
        b.aperture_fstop = 1 / ((1-u)/a.aperture_fstop + u/shot["fstop"])
        obj = a.focus_object
        wide = (base.matrix_world.col[2].xyz.dot(base.matrix_world.translation - obj.matrix_world.translation)
                if obj is not None else a.focus_distance)
        focus = 1 / ((1-u)/wide + u/focus)
    b.focus_distance = focus


def _check_visibility(scene, camera, hand, subjects, where):
    """Test the actual line of sight. Adjacent elbows can occlude a clear projection."""
    graph = bpy.context.evaluated_depsgraph_get()
    eye = camera.matrix_world.translation

    def first_surface(point):
        ray = (point - eye).normalized()
        origin = eye + ray * camera.data.clip_start
        # Collision proxies and photographic flags participate in ray_cast
        # even though Cycles excludes them from camera rays.
        while (origin - eye).length < camera.data.clip_end:
            hit, pos, _, _, obj, _ = scene.ray_cast(graph, origin, ray)
            if not hit:
                return None
            if obj.visible_camera and not obj.hide_render:
                return obj.name
            origin = pos + ray * .0001
        return None

    pads, props = subjects[:2], subjects[2:]
    fingers = {obj.name for obj in hand.children_recursive
               if "finger_vis" in obj.name or "pad_vis" in obj.name}
    hits = [first_surface(_center(obj)) for obj in pads]
    # One finger can hide its far partner, or the held object can hide it.
    assert any(name in fingers for name in hits), (where, "no visible fingers", hits)
    for obj in props:
        center = _center(obj)
        half = obj.matrix_world @ Vector(obj.bound_box[6]) - center
        # A finger may cover the bottle's middle. Probe along its longest
        # local axis, which remains vertical in the bottle's own coordinates.
        axis = obj.matrix_world.to_3x3().col[2].normalized()
        offset = axis * (.65 * abs(half.dot(axis)))
        hits = [first_surface(point) for point in (center, center + offset, center - offset)]
        assert any(name == obj.name or (name and name.startswith(obj.name + "_"))
                   for name in hits), (where, obj.name, "occluded", hits)


class ShotCamera:
    """Evaluate native cuts independently, or follow a common optical rail."""

    def __init__(self, scene, windows, fps):
        self.scene = scene
        self.original = scene.camera
        self.base = self.original
        if any("travel" in shot for shot in windows):
            # Keep F-curves, tracking targets and callbacks on the native
            # carrier. A single unkeyed body spans all exposure samples.
            self.original = self._new_view(self.base.name + "_Rail")
        self.fps = fps
        self.previous = None
        self.windows = []
        for shot in windows:
            if not (0 < shot.get("settle", 1.) <= 1 and shot["lens_mm"] > 0 and shot["fstop"] > 0):
                raise ValueError(f"Invalid camera settings in {shot['id']}")
            if shot.get("travel", {}).get("mode") == "zoom":
                poses = ()
            else:
                poses = (shot["from"], shot["to"])
            for pose in poses:
                if not (abs(pose["yaw_deg"]) < 90 and 0 < pose["elevation_deg"] < 90 and pose["width_m"] > 0):
                    raise ValueError(f"Invalid camera pose in {shot['id']}")
            camera = self.original
            if "travel" not in shot:
                camera = self._new_view(f"{self.base.name}_{shot['id']}")
                camera.data.lens = shot["lens_mm"]
                camera.data.dof.use_dof = True
                camera.data.dof.focus_object = None
                camera.data.dof.aperture_fstop = shot["fstop"]
            hand = scene.objects[shot["arm"] + "_hand_mount"]
            pads = [obj for obj in hand.children_recursive if "pad_vis" in obj.name]
            if len(pads) != 2:
                raise ValueError(f"Missing finger pads for {hand.name}")
            subjects = [scene.objects[name] for name in shot["subjects"]]
            self.windows.append((shot, camera, scene.objects[shot["anchor"]], hand, pads + subjects))

    def _new_view(self, name):
        data = self.base.data.copy()
        data.animation_data_clear()
        data.sensor_fit = "HORIZONTAL"
        camera = bpy.data.objects.new(name, data)
        camera.rotation_mode = "QUATERNION"
        self.scene.collection.objects.link(camera)
        return camera

    def _active(self, frame):
        return next((w for w in self.windows if w[0]["lo"] <= frame < w[0]["hi"]), None)

    def _moving(self, frame):
        return next((w for w in self.windows if "drive" in w[0] and
                     w[0]["drive"][0] <= frame < w[0]["drive"][-1]), None)

    def apply(self, local_frame):
        current = self._active(local_frame)
        if self.base is not self.original and (current is None or "travel" in current[0]):
            bpy.context.view_layer.update()
            move = self._moving(local_frame)
            body = self.original
            body["view_name"] = self.base.name + ("_" + current[0]["id"] if current else "")
            if move:
                shot, _, anchor = move[:3]
                body.data.dof.focus_object = None
                _travel(self.base, body, anchor, shot, local_frame)
            else:
                body.matrix_world = self.base.matrix_world
                a, b = self.base.data, body.data
                b.lens, b.shift_x, b.shift_y = a.lens, a.shift_x, a.shift_y
                b.dof.use_dof = a.dof.use_dof
                b.dof.focus_object = a.dof.focus_object
                b.dof.focus_distance = a.dof.focus_distance
                b.dof.aperture_fstop = a.dof.aperture_fstop
            self.scene.camera = body
            return
        if current is None:
            self.scene.camera = self.original
            return
        shot, camera, anchor, _, _ = current
        aim, back, width = _pose(shot, local_frame)
        # Width of the in-focus plane, in metres. Dolly without zooming.
        distance = width * camera.data.lens / camera.data.sensor_width
        camera.location = _center(anchor) + aim + back * distance
        camera.rotation_quaternion = (-back).to_track_quat("-Z", "Y")
        camera.data.dof.focus_distance = distance
        self.scene.camera = camera

    def audit(self, local_frame):
        """Check final scene transforms after the dependency graph update."""
        current = self._active(local_frame)
        move = self._moving(local_frame)
        if move:
            shot, camera, anchor, hand, subjects = move
            rendered = self.scene.camera
            assert rendered == camera and not camera.animation_data and not camera.constraints
            assert rendered.data.dof.focus_distance > rendered.data.clip_start
            assert abs(rendered.matrix_world.col[0].z) < 1.e-5
            if shot["travel"]["mode"] == "zoom":
                assert (rendered.matrix_world.translation-self.base.matrix_world.translation).length < 1.e-5
            self._motion(rendered, local_frame, shot["id"], shot["travel"]["mode"] == "orbit")
            if current is None:
                return
        if current is None:
            assert self.scene.camera == self.original
            self.previous = None
            return
        shot, camera, anchor, hand, subjects = current
        where = shot["id"], local_frame
        assert self.scene.camera == camera, where
        if not move:
            assert camera.data.lens == shot["lens_mm"], where
        assert not camera.animation_data and not camera.constraints, where

        def project(point):
            p = world_to_camera_view(self.scene, camera, point)
            assert camera.data.clip_start < p.z < camera.data.clip_end, where
            return p.x, p.y

        # Bottom origin. Reserve the caption band and both lines of the
        # upper-left cue. Check whole prop and pad bounds, plus wrist center.
        for obj in subjects:
            xy = [project(obj.matrix_world @ Vector(v)) for v in obj.bound_box]
            x0, y0 = map(min, zip(*xy))
            x1, y1 = map(max, zip(*xy))
            assert .04 < x0 < x1 < .96 and .095 < y0 < y1 < .965, (where, obj.name, xy)
            assert x0 > .32 or y1 < .83, (where, obj.name, xy)
        x, y = project(hand.matrix_world.translation)
        # A wide lead can show the wrist left of centre, below the cue band.
        left = .04 if move and y < .83 else .33
        assert left < x < .92 and .14 < y < .995, (where, hand.name, x, y)
        _check_visibility(self.scene, camera, hand, subjects, where)

        if not move:
            self._motion(camera, local_frame, camera.name, True)

    def _motion(self, camera, frame, key, orbit):
        # Do not reset the continuity check at either view boundary on a rail.
        # A zoom inherits the already audited native carriage displacement.
        matrix = camera.matrix_world.copy()
        if self.previous is not None and self.previous[0] == key:
            _, last, old = self.previous
            dt = (frame - last) / self.fps
            if dt > 0:
                speed = (matrix.translation - old.translation).length / dt
                angle = matrix.to_quaternion().rotation_difference(old.to_quaternion()).angle
                assert (not orbit or speed < .65) and angle < math.radians(22) * dt, (key, frame, speed, angle)
        else:
            print("[SHOT]", key, frame, camera.data.lens, "mm", flush=True)
        self.previous = key, frame, matrix
