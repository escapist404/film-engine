"""Locate individual Foley layers in the decoded master with a whitened matched filter.

The strongest match in the full search interval must be near the predicted sample.
An inconclusive match can reflect masking, reverberation or a very quiet layer.
It is not a measurement of subjective audibility.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess as sp
import sys

import numpy as np
from scipy import fft, ndimage

from film_engine.audio.foley import render  # noqa: E402
from film_engine.audio.mix import read_stereo, speech_envelope  # noqa: E402
from film_engine.tools.finish_master import sha256_file  # noqa: E402
from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, resolve_events  # noqa: E402


def match(dry, clip, rate, radius, side=False):
    """Find a delay without choosing the peak nearest the desired time."""
    size = fft.next_fast_len(len(clip))
    target, mixture = fft.rfft(dry, size), fft.rfft(clip, size)
    freq = fft.rfftfreq(size, 1 / rate)
    energy = ndimage.uniform_filter1d(np.abs(mixture)**2, max(5, round(75*size/rate)))
    weights = ((freq >= 65) & (freq < 13000)) / np.maximum(energy + .002*energy.mean(), 1e-18)
    score = fft.irfft(np.conj(target) * mixture * weights, size)[:2*radius+1]
    peak = np.argmax(np.abs(score) if side else score)
    # Estimate off-peak variation outside the main lobe.
    guard = max(1, round(.0015*rate))
    background = score[np.abs(np.arange(len(score)) - peak) > guard]
    spread = float(background.std()) if len(background) else 0.
    z = (abs(float(score[peak] - background.mean())) / spread if spread > 0 else 0.)
    return int(peak) - radius, z


def locate(media, pipeline, destination, *, search_ms=150., tolerance_samples=2, min_z=5.):
    paths = pipeline["paths"]
    report = json.loads((paths["audio_build"] / "foley_report.json").read_text())
    for path, key in ((paths["timeline"], "timeline_sha256"), (paths["audio_design"], "design_sha256"),
                      (paths["audio_mix"], "mix_sha256"),
                      (paths["audio_build"]/"foley.wav", "foley_sha256")):
        if sha256_file(path) != report[key]:
            raise ValueError(f"{path} changed after the mix was rendered")
    checksum = sha256_file(media)
    if media.resolve() != paths["audio_mix"]:
        audit = paths["audit_dir"] / media.with_suffix(".audit.json").name
        if not audit.is_file() or json.loads(audit.read_text())["sha256"] != checksum:
            raise ValueError("Run audit_master.py on this exact cut before measuring Foley")
    clock = json.loads(paths["timeline"].read_text())
    design = json.loads(paths["audio_design"].read_text())
    rate, count = report["sample_rate"], report["samples"]
    events = resolve_events(pipeline, clock)
    if events != clock["events"] or rate != pipeline["audit"]["sample_rate"]:
        raise ValueError("Stale event clock or sample rate")
    radius = round(rate * search_ms / 1000)
    if radius <= tolerance_samples or tolerance_samples < 0 or min_z <= 0:
        raise ValueError("Invalid match limits")
    raw = sp.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(media),
        "-map", "0:a:0", "-ac", "2", "-ar", str(rate), "-f", "f32le", "-",
    ])
    decoded = np.frombuffer(raw, dtype="<f4").reshape(-1, 2)
    if abs(len(decoded) - count) > rate / pipeline["base_fps"]:
        raise ValueError("Unexpected decoded duration")
    measured = []

    def inspect(row, dry):
        begin = row["start_sample"] - radius
        end = row["end_sample"] + radius
        clip = np.pad(decoded[max(0, begin):end], ((max(0, -begin), max(0, end-len(decoded))), (0, 0)))
        mid = match(dry, clip[:, 0] + clip[:, 1], rate, radius)
        side = match(dry, clip[:, 0] - clip[:, 1], rate, radius, side=True)
        good = [x for x in (mid, side) if abs(x[0]) <= tolerance_samples and x[1] >= min_z]
        best = max(good, key=lambda x: x[1]) if good else None
        category = "contact" if row["contact"] else "servo" if row["kind"] == "servo" else "motion"
        measured.append(dict(
            anchor=row["anchor"], kind=row["kind"], arm=row.get("arm", ""), category=category,
            source_frame=row["frame"], start_sample=row["start_sample"],
            matched=bool(good), lag_samples=best[0] if best else "",
            lag_ms=round(best[0]*1000/rate, 5) if best else "",
            mid_lag=mid[0], mid_z=round(mid[1], 3), side_lag=side[0], side_z=round(side[1], 3),
        ))

    stem, rows = render(design, events, pipeline["base_fps"], rate, count, observe_layer=inspect)
    speech = speech_envelope(clock, count, rate, design["mix"])
    for row in rows:
        row["duck_db"] = round(float(speech[row["sample"]]) * design["mix"]["foley_duck_db"], 3)
    if rows != report["events"] or not measured:
        raise ValueError("Foley model does not match the measured mix")
    recorded = read_stereo(paths["audio_build"]/"foley.wav", rate, count)
    # Allow two least significant bits for float to signed PCM24 conversion.
    if np.max(np.abs(recorded - stem)) > 2**-22:
        raise ValueError("Foley samples no longer match the stem used for the mix")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=measured[0])
        writer.writeheader()
        writer.writerows(measured)
    groups = {}
    for key in ("contact", "servo", "motion"):
        group = [x for x in measured if x["category"] == key]
        groups[key] = dict(matched=sum(r["matched"] for r in group), total=len(group))
    summary = dict(media_sha256=checksum, report_sha256=sha256_file(paths["audio_build"]/"foley_report.json"),
                   csv_sha256=sha256_file(destination), sample_rate=rate, search_ms=search_ms, min_z=min_z,
                   tolerance_samples=tolerance_samples, groups=groups)
    destination.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(groups, destination)
    return measured


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("media", nargs="?", type=Path, help="Audited movie, or the current PCM mix by default")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--search-ms", default=150., type=float)
    ap.add_argument("--min-z", type=float, default=5.)
    ap.add_argument("--tolerance-samples", type=int, default=2)
    args = ap.parse_args()
    pipeline = load_pipeline(args.config)
    media = args.media or pipeline["paths"]["audio_mix"]
    dest = pipeline["paths"]["audit_dir"] / media.with_suffix(".foley.csv").name
    locate(media, pipeline, dest, search_ms=args.search_ms, tolerance_samples=args.tolerance_samples,
           min_z=args.min_z)


if __name__ == "__main__":
    main()
