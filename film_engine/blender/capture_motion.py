"""Measure the *active* Blender camera and Franka links for the Foley pass.

The independent variable is the global edit tick. Fractional ticks are kept
when the render runs at a different rate. The samples describe joint motion,
including motion hidden by a cut, rather than camera-relative image flow.
"""
import json
import math
from bpy_extras.object_utils import world_to_camera_view

_DEFAULT_JAW_Y0_M = 0.0306011 - 0.023903315886855125


class MotionCapture:
    def __init__(self, scene, clock):
        self.scene = scene
        self.options = clock.pipeline["audit"]["motion_capture"]
        self.origin = clock.scene["start_frame"] - clock.scene["lead_in_frames"]
        self.arms = {}
        for ob in scene.objects:
            if not ob.name.endswith("_hand_mount"):
                continue
            name = ob.name.removesuffix("_hand_mount")
            hinges = [scene.objects.get(f"{name}_j{i}") for i in range(1, 8)]
            jaw = scene.objects.get(name + "_L_ok_hinge")
            if not all(hinges) or jaw is None:
                continue
            alias = self.options.get("aliases", {}).get(name, name)
            if alias in self.arms:
                raise ValueError(f"Duplicate arm alias {alias}")
            self.arms[alias] = ob, hinges, jaw
        if not self.arms:
            raise ValueError(f"No articulated arms in {clock.scene['id']}")
        self.rows = []

    def sample(self, tick):
        camera = self.scene.camera
        eye = camera.matrix_world.translation
        frame = self.origin + tick
        # Use the camera evaluated by master.py, including cuts and an off-axis lens.
        # The 4x4 rows map camera-local points to world coordinates in metres.
        optics = camera.data
        render = self.scene.render
        # The label follows the subject interval. A continuous zoom / orbit
        # can retain the same camera object before, during and after it.
        row = dict(frame=round(frame, 8), camera=camera.get("view_name", camera.name),
                   camera_object=camera.name, arms={},
                   eye_m=[round(v, 9) for v in eye],
                   camera_world=[[round(v, 9) for v in axis] for axis in camera.matrix_world],
                   lens_mm=round(optics.lens, 8), sensor_width_mm=round(optics.sensor_width, 8),
                   sensor_height_mm=round(optics.sensor_height, 8), sensor_fit=optics.sensor_fit,
                   shift_x=round(optics.shift_x, 9), shift_y=round(optics.shift_y, 9),
                   resolution=[render.resolution_x, render.resolution_y],
                   pixel_aspect=[render.pixel_aspect_x, render.pixel_aspect_y])
        scale, limit = self.options["pan_scale"], self.options["pan_limit"]
        jaw_y0 = float(self.options.get("jaw_y0_m", _DEFAULT_JAW_Y0_M))
        for name, (mount, axes, jaw) in self.arms.items():
            pos = mount.matrix_world.translation
            ndc = world_to_camera_view(self.scene, camera, pos)
            th = jaw.rotation_euler.x
            # Forward model of the parallel linkage used by theta_for_gap.
            gap = 2 * (jaw_y0 + .0376*math.cos(th) - .043*math.sin(th))
            row["arms"][name] = dict(
                q=[round(x.rotation_euler.z, 9) for x in axes],
                gap_mm=round(gap * 1000, 6), distance_m=round((pos-eye).length, 7),
                ndc=[round(v, 8) for v in ndc],
                pan=round(min(limit, max(-limit, (2*ndc.x-1)*scale)), 6))
        self.rows.append(json.dumps(row, allow_nan=False, separators=(",", ":")))

    def write(self, folder):
        target = folder / "motion.jsonl"
        tmp = target.with_suffix(".part")
        tmp.write_text("\n".join(self.rows)+"\n", encoding="utf-8")
        tmp.replace(target)
        print("MOTION CAPTURE", len(self.rows), sorted(self.arms), flush=True)
