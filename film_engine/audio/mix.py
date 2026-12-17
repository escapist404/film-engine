#!/usr/bin/env python3
"""Mix a supplied stereo bed, the synchronized VO and lab Foley without changing time."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy import signal
from scipy.io import wavfile

from film_engine.audio.fit_servos import clock_digest  # noqa: E402
from film_engine.audio.foley import amplitude, render, to_db  # noqa: E402
from film_engine.audio.timeline import script_hash  # noqa: E402
from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, resolve_events  # noqa: E402


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_stereo(path, sr, frames):
    rate, pcm = wavfile.read(path)
    if rate != sr or pcm.shape != (frames, 2) or pcm.dtype not in (np.int16, np.int32):
        raise ValueError(f"Expected {frames} stereo PCM frames at {sr} Hz in {path}")
    return pcm.astype(np.float32) / (2.**(pcm.itemsize*8-1))


def speech_envelope(timing, n, sr, mix):
    """Smooth pre-duck and release across words, relaxing in genuine pauses."""
    env = np.zeros(n, dtype=np.float32)
    attack = max(1, round(mix["lookahead_ms"] * sr / 1000))
    release = max(1, round(mix["release_ms"] * sr / 1000))
    for cue in timing["voice"].values():
        for word in cue["tokens"]:
            begin, end = (round(word[k]*sr) for k in ("start_sec", "end_sec"))
            a, b = max(0, begin-attack), min(n, end+release)
            t = np.arange(a, b)
            y = np.clip(np.minimum((t-begin)/attack+1, (end-t)/release+1), 0., 1.)
            env[a:b] = np.maximum(env[a:b], y*y*(3-2*y))
    return env


def duck(track, env, sr, band, peak_cut, band_cut, gain=0.):
    """Apply attenuation in place. Zero-phase filtering preserves contact timing."""
    filt = signal.butter(2, band, btype="bandpass", fs=sr, output="sos")
    env_gain = amplitude(gain + env*peak_cut)
    for ch in range(2):
        pocket = signal.sosfiltfilt(filt, track[:, ch])
        track[:, ch] += pocket * env * (amplitude(band_cut)-1)
        track[:, ch] *= env_gain


def meter(path):
    run = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-i", str(path),
                          "-af", "ebur128=peak=true:framelog=verbose", "-f", "null", "-"],
                         capture_output=True, text=True, check=True)
    summary = run.stderr.split("Summary:")[-1]
    def field(pattern):
        match = re.search(pattern, summary)
        if not match:
            raise RuntimeError(f"Unreadable EBU R128 measurement {summary}")
        return float(match[1])
    return {"lufs": field(r"\bI:\s+([-\d.]+)\s+LUFS"),
            "lra_lu": field(r"\bLRA:\s+([\d.]+)\s+LU"),
            "true_peak_db": field(r"Peak:\s+([-\d.]+)\s+dBFS")}


def limit(track, sr, mix, ceiling):
    """Stereo-linked, zero-latency lookahead limiter with an offline release tail."""
    # Evaluate intersample peaks with overlap, keeping memory bounded for longer takes.
    peaks = np.empty(len(track), np.float32)
    for start in range(0, len(track), sr):
        end = min(start + sr, len(track))
        a, b = max(0, start-32), min(end+32, len(track))
        up = signal.resample_poly(track[a:b], 4, 1, axis=0)
        peaks[start:end] = np.abs(up.reshape(-1, 4, 2)[start-a:end-a]).max(axis=(1, 2))
    # Use a 1 ms gain grid. Both ends of a block must satisfy its worst peak.
    hop = max(1, round(sr / 1000))
    times = np.arange(0, len(track), hop)
    block = np.maximum.reduceat(peaks, times)
    reduction = np.maximum(0., 20*np.log10(np.maximum(block, 1e-10))-ceiling)
    curve = np.maximum(np.r_[0., reduction], np.r_[reduction, 0.])
    decay = np.exp(-3*hop/(sr*mix["limiter_release_ms"]*.001))
    for i in range(1, len(curve)):
        curve[i] = max(curve[i], curve[i-1]*decay)
    # Smoothstep pre-attack into a transient. Do not move its onset in the audio.
    attack = max(1, round(sr*mix["limiter_attack_ms"]*.001/hop))
    release_curve = curve.copy()
    for d in range(1, attack):
        u = 1-d/attack
        curve[:-d] = np.maximum(curve[:-d], release_curve[d:] * u*u*(3-2*u))
    gain = np.interp(np.arange(len(track)), np.arange(len(curve))*hop,
                     amplitude(-curve)).astype(np.float32)
    track *= gain[:, None]
    return {"gain_reduction_peak_db": round(-to_db(gain.min()), 3),
            "gain_reduction_over_1db_pct": round(100*float(np.mean(gain < amplitude(-1))), 4)}


def write24(dest, sr, samples):
    if not np.all(np.isfinite(samples)) or np.max(np.abs(samples)) >= 1:
        raise ValueError(f"Refusing invalid or clipped PCM for {dest.name}")
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le",
                    "-ar", str(sr), "-ac", "2", "-i", "pipe:0", "-c:a", "pcm_s24le",
                    str(dest)], input=samples.astype("<f4", copy=False).tobytes(), check=True)


def mix_audio(pipeline):
    paths = pipeline["paths"]
    design = json.loads(paths["audio_design"].read_text())
    timing = json.loads(paths["timeline"].read_text())
    script = json.loads(paths["narration"].read_text())
    if timing["scriptHash"] != script_hash(script) or timing["events"] != resolve_events(pipeline, timing):
        raise ValueError("Stale script or edit events. Rebuild the voice timeline before mixing.")
    fit = design.get("servo_fit")
    if fit and fit["clock_sha256"] != clock_digest(pipeline, timing["events"], design):
        raise ValueError("The picture clock or cameras changed. Refit the measured arms with audio/fit_servos.py.")
    if sha256(paths["audio_voice"]) != timing["voiceHash"]:
        raise ValueError("The voice and timing files are from different builds")
    sr, fps = pipeline["audit"]["sample_rate"], pipeline["base_fps"]
    n = round(pipeline["total_base_frames"] * sr / fps)
    mix = design["mix"]
    dest, work = paths["audio_mix"], paths["audio_build"]
    if not paths["audio_bed"].is_file():
        raise FileNotFoundError(f"Provide the existing music stem at {paths['audio_bed']}")
    if paths["audio_bed"] in (dest, paths["audio_voice"], work / "foley.wav"):
        raise ValueError("The supplied bed must be an independent, read-only input")
    bed_hash = sha256(paths["audio_bed"])
    expected_bed = pipeline.get("audit", {}).get("audio_bed_sha256")
    if expected_bed and bed_hash != expected_bed:
        raise ValueError(
            f"Music stem hash mismatch for {paths['audio_bed']}: expected {expected_bed}, got {bed_hash}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as folder:
        folder = Path(folder)
        foley, rows = render(design, timing["events"], fps, sr, n)
        write24(folder / "foley.wav", sr, foley)
        speech = speech_envelope(timing, n, sr, mix)
        duck(foley, speech, sr, mix["speech_band_hz"], mix["foley_duck_db"], mix["foley_band_cut_db"])
        for row in rows:
            row["duck_db"] = round(float(speech[row["sample"]]) * mix["foley_duck_db"], 3)
        master = read_stereo(paths["audio_bed"], sr, n)
        duck(master, speech, sr, mix["speech_band_hz"], mix["speech_duck_db"],
             mix["bed_band_cut_db"], mix["bed_db"])
        del speech
        master += foley
        del foley
        master += read_stereo(paths["audio_voice"], sr, n)
        raw = folder / "premix.wav"
        wavfile.write(raw, sr, master)
        before = meter(raw)
        raw.unlink()
        gain = mix["target_lufs"] - before["lufs"]
        master *= amplitude(gain)
        limiter = limit(master, sr, mix, mix["ceiling_dbtp"]-.15)
        temp = folder / "master.wav"
        write24(temp, sr, master)
        after = meter(temp)
        if (abs(after["lufs"]-mix["target_lufs"]) > mix["lufs_tolerance"] or
                after["true_peak_db"] > min(mix["ceiling_dbtp"], pipeline["audit"]["max_true_peak_db"])):
            raise ValueError(f"Out of loudness or true-peak range: {after}")
        if sha256(paths["audio_bed"]) != bed_hash:
            raise ValueError("The bed changed during this mix")
        report = {**after, **limiter, "sample_rate": sr, "samples": n, "fps": fps,
                  "pre_limiter_lufs": before["lufs"], "makeup_db": round(gain, 2),
                  "bed_sha256": bed_hash, "voice_sha256": timing["voiceHash"],
                  "timeline_sha256": sha256(paths["timeline"]), "design_sha256": sha256(paths["audio_design"]),
                  "mix_sha256": sha256(temp), "foley_sha256": sha256(folder / "foley.wav"),
                  "servo_fit": fit, "events": rows}
        (folder / "foley.wav").replace(work / "foley.wav")
        temp.replace(dest)
        (work / "foley_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"{len(rows)} Foley layers, {n} samples per channel, {after['lufs']} LUFS, "
              f"{after['true_peak_db']} dBTP, LRA {after['lra_lu']} LU, {limiter}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    mix_audio(load_pipeline(parser.parse_args().config))
