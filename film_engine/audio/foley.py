"""Deterministic non-musical lab Foley. All contacts use the resolved picture clock."""
from __future__ import annotations

import hashlib
import json
from math import pi

import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator


def amplitude(db):
    return 10**(db/20)


def to_db(level):
    return float(20 * np.log10(max(level, 1e-12)))


def range_gain(distance_m, reference_m):
    """Pressure at the current listener relative to the calibrated take.

    Use the same close-range cap and room falloff for motors and contacts.
    """
    if (not np.all(np.isfinite(distance_m)) or np.any(np.asarray(distance_m) <= 0.)
            or not np.isfinite(reference_m) or reference_m <= 0.):
        raise ValueError("Invalid Foley range")
    return (max(reference_m, 1.) / np.maximum(distance_m, 1.))**.58


def _normalized(x):
    peak = np.max(np.abs(x))
    if not np.isfinite(peak) or peak < 1e-12:
        raise ValueError("Empty or invalid Foley signal")
    return x / peak


def _noise(rng, count, sr, lo, hi):
    filt = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
    return _normalized(signal.sosfilt(filt, rng.standard_normal(count)))


def impact(material, rng, sr):
    """Excite inharmonic shell resonances with a short grainy strike.

    The Q of each resonator follows its measured-in-ms decay parameter.
    Only local contact chatter is part of the material. Separate collisions
    belong to the picture clock and get their own excitation and report row.
    """
    chatter = material.get("bounces", [])
    span = 6 * max(x[1] for x in material["body"]) + max((x[0] for x in chatter), default=0.)
    n = round(span * sr / 1000)
    t = np.arange(n) / sr
    strike = _noise(rng, n, sr, *material["contact_band_hz"])
    strike *= np.exp(-t * 1000 / material["contact_ms"])
    excitation = strike * np.exp(-t/.00048)
    excitation[0] += 1.
    hit = .68 * _normalized(strike)
    spread = rng.uniform(.963, 1.033)
    if "reference_m_s" in material:
        # One ball and surface keep their own modes through a bounce train.
        # Vary only the felt noise, not the force exciting each resonance.
        excitation[1:] = 0.
        excitation[0] = 1.
        hit *= .65
        spread = 1.
    for freq, decay, scale in material["body"]:
        freq *= spread
        q = pi * freq * decay / 1000
        b, a = signal.iirpeak(freq, q, fs=sr)
        hit += scale * _normalized(signal.lfilter(b, a, excitation))
    if "rub" in material:
        # Brief shear while the contacting surfaces take up the load. This
        # decays out of the same contact and introduces no second strike.
        low, high, decay_ms, level = material["rub"]
        grain = _noise(rng, n, sr, low, high)
        grain *= (1.-np.exp(-t/.001))*np.exp(-t*1000/decay_ms)
        hit += level * _normalized(grain)
    hit *= 1 - np.exp(-t/.00016)
    result = hit.copy()
    for delay, gain in chatter:
        shift = round(delay * sr / 1000 * rng.uniform(.92, 1.08))
        result[shift:] += hit[:-shift] * gain
    result[-round(sr*.005):] *= np.linspace(1., 0., round(sr*.005))
    return _normalized(result)


def collision_gain(event, reference):
    """Radiated amplitude follows the square root of dissipated normal energy.

    Mass and conversion efficiency are folded into the material's reference
    level. The velocities come directly from the contact solver, including
    the final inelastic landing where the outgoing velocity reaches zero.
    """
    incoming, outgoing = event["normal_in_m_s"], event["normal_out_m_s"]
    if not 0 <= outgoing < incoming or not reference > 0:
        raise ValueError(f"Invalid normal impact velocities {incoming}, {outgoing}")
    return float(np.sqrt((incoming-outgoing)*(incoming+outgoing)) / reference)


def _motor_band(rate, width, rng, sr):
    """A speed-locked shaft order with short, incoherent sidebands.

    Interpolated quadrature noise decorrelates individual teeth. The rotation
    follows measured motion, including stalls. There is no free-running tone.
    """
    count = len(rate)
    index = np.arange(count)
    def texture(hz):
        grid = np.arange(0., count + sr/hz, sr/hz)
        return np.interp(index, grid, rng.standard_normal(len(grid)))
    # Small changes in load broaden the motor and gear lines at high speed.
    rate = np.abs(rate)
    phase = (2*pi/sr) * np.cumsum(rate * (1. + .004*texture(31.)))
    phase += rng.uniform(0., 2*pi)
    grain = np.sin(phase)*(.72 + .115*texture(width))
    grain += np.cos(phase)*.14*texture(width)
    return grain * np.clip((rate-95.)/180., 0., 1.) / (1.+(rate/1650.)**4)


def _bearing(rate, rng, sr):
    """Uneven rolling contacts indexed by accumulated shaft travel."""
    phase = np.cumsum(rate/sr)
    count = int(phase[-1])
    pressure = np.zeros(len(rate))
    if count:
        teeth = np.arange(count) + rng.uniform(.25, .75, count)
        i = np.searchsorted(phase, teeth)
        # Normalize impulse density at steady speed, allowing very slow
        # bearings to fall silent instead of producing isolated loud ticks.
        scale = np.sqrt(sr/np.maximum(80., rate[i]))
        pressure[i] = scale * rng.normal(.21, .98, count)
    return pressure


def _shell(excitation, sr, modes):
    """Scatter local contact pressure through short damped housing modes."""
    out = np.zeros_like(excitation)
    for hz, q, level in modes:
        b, a = signal.iirpeak(hz, q, fs=sr)
        # For this biquad, impulse response energy equals b[0].
        out += level * signal.lfilter(b, a, excitation)/np.sqrt(b[0])
    return out


def servo(spec, count, rng, sr, *, bearing_decay_ms=0., housing_transmission=1.):
    """Dry actuator pressure and stereo position at the native sample rate.

    Columns are phase, joint speed norm (rad/s), jaw speed (mm/s), range (m),
    pan, visibility, signed q1..q7 rates (rad/s) and finger separation (mm).
    The first five columns are retained for audit and isolated bench tests.
    A measured stroke belongs to one camera, with no movement across a cut.
    """
    if not np.isfinite(bearing_decay_ms) or bearing_decay_ms < 0:
        raise ValueError("Invalid bearing decay")
    if not np.isfinite(housing_transmission) or not 0. <= housing_transmission <= 1.:
        raise ValueError("Invalid motor housing transmission")
    knots = np.asarray(spec["trajectory"], dtype=float)
    if (knots.ndim != 2 or knots.shape[1] not in (5, 6, 14) or len(knots) < 2 or
            not np.all(np.isfinite(knots)) or np.any(np.diff(knots[:, 0]) <= 0) or
            knots[0, 0] != 0 or knots[-1, 0] != 1 or np.any(knots[:, 1:3] < 0) or
            np.any(knots[:, 3] <= 0) or np.any(np.abs(knots[:, 4]) > 1) or
            np.any((knots[:, 5:6] < 0) | (knots[:, 5:6] > 1)) or
            ("arm" in spec and knots.shape[1] != 14)):
        raise ValueError(f"Invalid servo trajectory at {spec['anchor']}")
    if knots.shape[1] == 14:
        norm = np.linalg.norm(knots[:, 6:13], axis=1)
        if np.any(abs(knots[:, 1]-norm) > .00008) or np.any(knots[:, 13] < 0):
            raise ValueError(f"Inconsistent joint rates or aperture at {spec['anchor']}")
    # Half-open strokes leave the next shot's first sample untouched.
    phase = np.arange(count) / count
    axes = knots
    if "axis_rows" in spec:
        rows = np.asarray(spec["axis_rows"])
        if (rows.ndim != 1 or len(rows) < 2 or rows.dtype.kind != "i" or
                rows[0] != 0 or rows[-1] != len(knots)-1 or np.any(np.diff(rows) <= 0)):
            raise ValueError("Invalid servo drive knots")
        axes = knots[rows]
    values = PchipInterpolator(axes[:, 0], axes[:, 1:])(phase).T
    if axes is not knots:
        # Extra listener samples refine range, pan and visibility only.
        values[2:5] = PchipInterpolator(knots[:, 0], knots[:, 3:6])(phase).T
    speed, jaw, distance, position = values[:4]
    ratio = spec.get("stroke_s", count/sr) * sr / count
    if len(values) == 13:
        rates, gap = values[5:12]*ratio, values[12]
    else:
        rates, gap = speed[None, :]*ratio, 40.
    # Independent bearing and reducer orders for each moving axis. These
    # effective orders are Foley parameters, not manufacturer specifications.
    # The rate norm apportions pressure so seven axes do not sum coherently.
    angular = np.abs(rates)
    norm = np.linalg.norm(rates, axis=0)
    speed = np.minimum(norm, 2.6)
    arm = np.zeros(count)
    rolling = np.zeros(count)
    for axis, reduction, teeth in zip(angular, (126,126,107,107,93,86,82),
                                     (39,39,43,43,51,55,55)):
        if axis.max() < .001:
            continue
        rotor = axis * (reduction/(2*pi))
        winding = _motor_band(rotor*15, 26., rng, sr)
        gear = _motor_band(rotor*teeth, 44., rng, sr)
        torque = np.abs(np.gradient(axis))*sr
        load = 1. + .18*torque/(torque+2.8)
        weight = axis*load/np.maximum(.001, norm)
        arm += (.155*winding + .225*gear)*weight
        rolling += _bearing(rotor*31.7, rng, sr)*weight
    if bearing_decay_ms:
        # A compliant contact spreads each bearing impulse before it reaches
        # the housing. Keep unit DC gain and leave the shaft orders, finger
        # drive, room returns and discrete contact events independent.
        pole = np.exp(-1000. / (sr * bearing_decay_ms))
        rolling = signal.lfilter([1.-pole], [1., -pole], rolling)
    # Attenuate housing radiation at its source. Keep the shaft orders,
    # actuator timing and room returns independent of the casing treatment.
    arm += housing_transmission * .16 * _shell(rolling, sr, [(197, 4, .20), (352, 8, .22), (769, 9, .16), (1391, 6, .12)])

    def casing(low, high):
        x = _noise(rng, count, sr, low, high)
        return x / np.sqrt(np.mean(x*x))

    # The shell scatters bearing vibration locally. Its response also keeps
    # very slow joints audible when their shaft orders fall below hearing.
    scattered = .009*casing(205, 315) + .021*casing(410, 640) + .012*casing(805, 1215)
    arm += housing_transmission * scattered
    x = arm * speed**.66 * np.minimum(1., speed/.012)

    # Invert the differential linkage in capture_motion: aperture = 2(y0 +
    # 37.6 cos(theta) - 43 sin(theta)) mm. At the same mm/s, a wider grasp
    # drives the finger motor faster. The gear housing is smaller and drier.
    jacobian = 2.*np.sqrt(np.maximum(1., 37.6**2 + 43**2 - (gap/2.-6.697784)**2))
    jaw_rate = np.maximum(0., jaw * ratio / jacobian)
    if np.max(jaw_rate) > .001:
        drive = _motor_band(jaw_rate*273., 35., rng, sr)
        mesh = _motor_band(jaw_rate*602., 58., rng, sr)
        finger = .17*drive + .185*mesh
        finger += housing_transmission * .019*casing(409, 523)
        finger += housing_transmission * .010*casing(991, 1320)
        finger += housing_transmission * .14 * _shell(
            _bearing(jaw_rate*288., rng, sr), sr,
            [(336, 8, .235), (637, 10, .22), (932, 8, .13), (1835, 7, .064)])
        load = np.abs(np.gradient(jaw_rate))*sr
        finger *= 1.+.16*load/(load+5.)
        x += .58*finger*np.minimum(2.1, jaw_rate)**.68*np.minimum(1., jaw_rate/.01)
    x *= range_gain(distance, 2.)
    if len(values) >= 5:
        x *= np.clip(values[4], 0., 1.)
    x *= np.minimum(1., np.minimum(phase, 1.-phase)*count/(.008*sr))
    return x, position


def linear_travel(u, stroke_m, duration_s):
    """Signed travel and velocity on the same rest-to-rest clock as the guides."""
    if not (np.isfinite(stroke_m) and stroke_m and np.isfinite(duration_s) and duration_s > 0):
        raise ValueError("Invalid linear drive stroke or duration")
    u = np.clip(u, 0., 1.)
    return (stroke_m*u**3*(10.+u*(-15.+6.*u)),
            stroke_m/duration_s * 30.*(u*(1.-u))**2)


def _linear_drive(kind, stroke_m, duration_s, roughness, rng, sr):
    """Sliding friction, motor pressure and housing vibration without a strike.

    Bearing passages and drive orders are indexed by metres travelled. The
    shared shutter moves at a lower speed on return. A lined partition slot
    radiates less upper-frequency friction than an exposed steel guide.
    """
    n = len(roughness)
    u = np.arange(n) / (sr*duration_s)
    _, velocity = linear_travel(u, stroke_m, duration_s)
    speed = np.abs(velocity)
    housing, bearing, rub, order_per_m, grain, reference = {
        "shutter": ((104, 230), (530, 1720), .52, 240., .056, 2.),
        "ram": ((78, 178), (290, 725), .39, 145., .048, 2.),
        "partition": ((87, 196), (341, 955), .31, 108., .031, 3.3),
    }[kind]
    body = .16 * _noise(rng, n, sr, *housing)
    body += .32 * rub * _noise(rng, n, sr, *bearing) * roughness * (.5 + speed/reference)
    rate = order_per_m * speed
    body += .12 * _motor_band(2.*rate, 38., rng, sr)
    body += .18 * grain * _shell(_bearing(rate*.28, rng, sr), sr,
                           [(178, 6, 1.), (416, 9, .76), (1163, 6, .42)])
    # Motion occupies [start, end). The final sample already has negligible
    # pressure. Make the transition to the silent hold precisely zero.
    body[-1] = 0.
    peak = 1.875 * abs(stroke_m) / duration_s
    return .56 * _normalized(body * speed**.72) * (peak/reference)**.72


def _moving_view(views, count, sr):
    """Resolve one drive through camera cuts without restarting its motion."""
    pan, gain = np.empty(count), np.empty(count)
    start = 0
    for i, segment in enumerate(views):
        t, p, distance, scale = np.asarray(segment["path"]).T
        if (not np.all(np.isfinite([t, p, distance, scale])) or np.any(np.diff(t) <= 0)
                or t[0] < 0 or t[-1] > 1 or np.any(abs(p) > 1) or np.any(distance <= 0)
                or np.any(scale < 0) or round(t[0]*count) != start):
            raise ValueError("Invalid camera segment for Foley mechanism")
        end = count if i+1 == len(views) else round(views[i+1]["path"][0][0]*count)
        if end <= start or t[-1]*count > end+.5:
            raise ValueError("Overlapping or empty camera segments for Foley mechanism")
        u = np.arange(start, end)/count
        pan[start:end] = np.interp(u, t, p)
        gain[start:end] = np.interp(u, t, scale)
        # A short spatial transition avoids a discontinuity at the edit.
        # It changes neither shaft phase nor the start and stop clocks.
        if start:
            n = min(round(.006*sr), end-start)
            blend = np.linspace(0., 1., n)
            for track in (gain, pan):
                track[start:start+n] = (1.-blend)*track[start-1] + blend*track[start:start+n]
        start = end
    if start != count:
        raise ValueError("Incomplete Foley camera path")
    return pan, gain


def movement(kind, count, rng, sr, *, stroke_m=None, duration_s=None):
    """Non-impulsive textures bounded by the mechanism's motion interval."""
    u = np.linspace(0., 1., count)
    t = np.arange(count) / sr
    roughness = np.interp(u, np.linspace(0., 1., max(3, round(37*count/sr))),
                          rng.uniform(.55, 1., max(3, round(37*count/sr))))
    if kind == "skid":
        # The bottle loses its axial velocity linearly under Coulomb friction.
        x = _noise(rng, count, sr, 510, 3100) * roughness
        x += .53*_noise(rng, count, sr, 205, 510)
        x *= (1-np.exp(-t/.002)) * (1-u)**.72
    elif kind == "roll":
        x = _noise(rng, count, sr, 92, 405) + .39*_noise(rng, count, sr, 660, 1560)
        x *= roughness * (1-.15*u) * (1-np.exp(-t/.006)) * np.minimum(1., (1-u)*22)
    elif kind in ("shutter", "ram", "partition"):
        if stroke_m is None:
            raise ValueError("Linear drives require a measured stroke")
        return _linear_drive(kind, stroke_m, count/sr if duration_s is None else duration_s,
                             roughness, rng, sr)
    elif kind == "screen_rail":
        # The chart remains on its original cubic, off-camera approach.
        speed = 4.*u*(1.-u)
        x = .12 * _noise(rng, count, sr, 115, 272) + .11 * _motor_band(510.*speed, 30., rng, sr)
        x += .12 * _noise(rng, count, sr, 640, 1830) * roughness * (.5 + speed)
        x *= .16 + .84 * u*u*(3.-2.*u)
        x *= speed**.72
    elif kind == "bank_glide":
        # Eighteen docks per side. Derivative of the 1.88 m quintic travel
        # in atlas.update. Glides rub on wear strips without a terminal hit.
        velocity = (1.88 * sr/count) * 30.*u*u*(1.-u)**2
        contact = .18 * _noise(rng, count, sr, 124, 303) + .12 * _motor_band(1080.*velocity, 30., rng, sr)
        contact += .16 * roughness * _noise(rng, count, sr, 535, 1230)
        x = contact * velocity**.74
    elif kind in ("pad_set", "stem_unload"):
        # Elastomer compression and relief follow a minimum-jerk stroke.
        # The cutting is unsupported after the last sample of stem_unload.
        x = _noise(rng, count, sr, 220, 705)
        x += (.47 if kind == "pad_set" else .89)*_noise(rng, count, sr, 891, 3520)
        x *= roughness * (4.*u*(1.-u))**1.38
    elif kind in ("carton_flex", "carton_scuff"):
        # Corrugated stock creases under load. The lighter scuff ends as
        # the lip loses contact, with no energy during the static hold.
        x = .52*_noise(rng, count, sr, 228, 760) + _noise(rng, count, sr, 830, 4200)
        x *= roughness**2 * (1.-np.exp(-t/.005)) * (1.-u)**.65
        if kind == "carton_scuff":
            x *= u
    elif kind in ("plunger", "spring_return"):
        # Derivative of the 6 mm guide stroke in press_station._ramp.
        # Entry and separation are at speed, the held position is at rest.
        v = u if kind == "plunger" else 1.-u
        speed = (1.-v)**2*(1.+2.*v+15.*v*v)
        x = _noise(rng, count, sr, 463, 1290) + .33*_noise(rng, count, sr, 1440, 2860)
        x *= roughness * speed**.72 * np.minimum(1., v*count/(.002*sr))
    else:
        raise ValueError(f"Unknown movement {kind!r}")
    return _normalized(x)


def _room_noise(out, end, settings, sr, rng):
    """Low, decorrelated ventilation noise that drops out with the lab lights."""
    if not 0 < end <= len(out):
        raise ValueError("Invalid room tone range")
    ramp = round(sr*settings["fade_s"])
    for ch in range(out.shape[1]):
        x = _noise(rng, end, sr, 64, 342)
        x += .21*_noise(rng, end, sr, 390, 3180)
        x *= amplitude(settings["floor_rms_dbfs"]) / np.sqrt(np.mean(x**2))
        x[:ramp] *= np.linspace(0., 1., ramp)
        x[-ramp:] *= np.linspace(1., 0., ramp)
        out[:end, ch] += x


def _place(out, dry, start, pan, room, sr):
    """Equal-power placement with quieter, wider early wall returns."""
    gains = np.sqrt(np.stack((1-pan, 1+pan), axis=-1))
    out[start:start+len(dry)] += dry[:, None] * gains
    reflected = np.sqrt(np.stack((1+.42*pan, 1-.42*pan), axis=-1))
    echo = dry[:, None] * reflected
    for i, (delay_ms, gain_db) in enumerate(room["reflections"]):
        arrival = start + round(sr * delay_ms / 1000)
        length = min(len(out)-arrival, len(dry))
        if length > 0:
            stereo = np.full(2, amplitude(gain_db))
            stereo[i % 2] *= .68
            out[arrival:arrival+length] += echo[:length] * stereo


def render(design, events, fps, sr, count, *, observe_layer=None):
    """Return a full-length pre-duck stereo stem and contact timing evidence."""
    out = np.zeros((count, 2), dtype=np.float32)
    room = design["room"]
    rows = []
    def marker(name):
        return round(events[name]["frame"] * sr / fps)
    if room.get("ventilation_enabled", True):
        _room_noise(out, marker(room["stop"]), room, sr, np.random.default_rng(design["seed"]))
    for spec in design["events"]:
        name, kind = spec["anchor"], spec["kind"]
        pan = float(spec.get("pan", 0.))
        if not -1 <= pan <= 1 or not -1 <= spec.get("pan_end", pan) <= 1:
            raise ValueError(f"Invalid pan at {name}")
        # A new unrelated event must never change the sound of an existing one.
        source = spec.get("arm", spec.get("emitter", name if "point_m" in spec else pan))
        if kind == "servo":
            source = (source, spec.get("texture_camera", spec.get("camera")), spec.get("offset_s", 0.))
        else:
            source = spec.get("texture_seed", source)
        key = json.dumps([design["seed"], name, kind, source, "arrive_s" in spec]).encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
        sample = marker(name)
        start = sample
        extra = {}
        if kind in design["materials"]:
            material = design["materials"][kind]
            x = impact(material, rng, sr)
            if "reference_m_s" in material:
                gain = collision_gain(events[name], material["reference_m_s"])
                x *= gain
                extra["collision_gain_db"] = round(to_db(gain), 3)
        else:
            if sum(k in spec for k in ("arrive_s", "duration_s", "until")) != 1:
                raise ValueError(f"Motion event requires exactly one duration {spec}")
            if "arrive_s" in spec:
                start -= round(spec["arrive_s"] * sr)
                end = sample
            elif "duration_s" in spec:
                # The event can lie inside a measured stroke. Both ends
                # use the same sample clock even for a fractional anchor.
                base = events[name]["frame"]/fps + spec.get("offset_s", 0.)
                start = round(base * sr)
                end = round((base + spec["duration_s"]) * sr)
            else:
                end = marker(spec["until"])
            if end <= start:
                raise ValueError(f"Nonpositive motion interval {spec}")
            if kind == "servo":
                motor = design.get("motors", {}).get(spec["arm"], {})
                x, pan = servo(spec, end-start, rng, sr,
                               bearing_decay_ms=motor.get("bearing_decay_ms", 0.),
                               housing_transmission=motor.get("housing_transmission", 1.))
                track = np.asarray(spec["trajectory"])
                extra.update(arm=spec["arm"], camera=spec.get("camera"),
                             distance_m=[float(track[:, 3].min()), float(track[:, 3].max())],
                             pan_range=[float(track[:, 4].min()), float(track[:, 4].max())])
            else:
                duration = spec.get("duration_s", (end-start)/sr)
                if "stroke_m" in spec:
                    if "until" in spec:
                        duration = (events[spec["until"]]["frame"]-events[name]["frame"])/fps
                    extra.update(stroke_m=spec["stroke_m"], duration_s=duration,
                                 peak_speed_m_s=1.875*abs(spec["stroke_m"])/duration)
                x = movement(kind, end-start, rng, sr, stroke_m=spec.get("stroke_m"),
                             duration_s=duration)
                if "views" in spec:
                    pan, scale = _moving_view(spec["views"], len(x), sr)
                    x *= scale
                    extra.update(emitter=spec.get("emitter", name), cameras=[s["camera"] for s in spec["views"]],
                                 pan_range=[float(pan.min()), float(pan.max())])
                elif "pan_end" in spec:
                    u = np.linspace(0., 1., len(x))
                    if kind == "screen_rail":
                        u = u*u*(3.-2.*u)
                    elif kind == "shutter":
                        u = u**3*(10.-15.*u+6.*u*u)
                    pan = pan + (spec["pan_end"]-pan)*u
        if start < 0 or start+len(x) > count:
            raise ValueError(f"Foley exceeds the master duration at {name}")
        if "peak_reference_m" in spec:
            if kind == "servo" or "views" in spec:
                raise ValueError(f"Motion already has its own range curve at {name}")
            gain = range_gain(spec["distance_m"], spec["peak_reference_m"])
            x *= gain
            extra.update(distance_m=spec["distance_m"], range_gain_db=round(to_db(gain), 3))
        dry = x * amplitude(spec["reference_dbfs"] if kind == "servo" else spec["peak_dbfs"])
        # Trim the drive and its room returns together, leaving contact impulses intact.
        if kind in {"servo", "shutter", "partition", "ram", "bank_glide", "screen_rail"}:
            dry *= amplitude(design.get("mix", {}).get("drive_trim_db", 0.))
        _place(out, dry, start, pan, room, sr)
        active = np.flatnonzero(np.abs(x) > .01*np.max(np.abs(x)))
        if not active.size:
            raise ValueError(f"Silent Foley layer at {name}")
        onset_samples = int(active[0])
        rows.append({"anchor": name, "kind": kind, "frame": events[name]["frame"],
                     "sample": sample, "start_sample": start, "end_sample": start+len(x),
                     "offset_ms": round(1000*(sample/sr-events[name]["sec"]), 6),
                     "onset_ms": round((start+onset_samples-sample)*1000/sr, 3),
                     "contact": kind in design["materials"],
                     "peak_dbfs": round(to_db(np.max(np.abs(dry))), 2),
                     "pan": round(float(np.mean(pan)), 3), **extra})
        if observe_layer is not None:
            observe_layer(rows[-1].copy(), dry.copy())
    if np.max(np.abs(out)) >= 1. or not np.all(np.isfinite(out)):
        raise ValueError("Foley stem is invalid or would clip")
    return out, rows
