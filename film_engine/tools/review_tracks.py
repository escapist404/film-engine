"""Copy a verified picture to silent and dialogue-plus-Foley review variants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory

from film_engine.audio.mix import amplitude, duck, limit, meter, read_stereo, sha256, speech_envelope, write24  # noqa: E402
from film_engine.tools.compare_shots import movie_info  # noqa: E402
from film_engine.tools.render_spec import DEFAULT_CONFIG, load_pipeline, total_output_frames  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dialogue_track(pipeline, folder, reference):
    """Retain the measured speech ducking and final gain, then re-limit the two stems."""
    paths = pipeline["paths"]
    sources = {"timeline": paths["timeline"], "voice": paths["audio_voice"],
               "foley": paths["audio_build"] / "foley.wav", "design": paths["audio_design"]}
    for name, path in sources.items():
        if sha256(path) != reference[name+"_sha256"]:
            raise ValueError(f"Review track input changed: {path}")
    sr = pipeline["audit"]["sample_rate"]
    count = round(pipeline["total_base_frames"] * sr / pipeline["base_fps"])
    if (sr, count) != (reference["sample_rate"], reference["samples"]):
        raise ValueError("Audio duration or rate differs from the current edit")
    mix = read(sources["design"])["mix"]
    track = read_stereo(sources["foley"], sr, count)
    env = speech_envelope(read(sources["timeline"]), count, sr, mix)
    duck(track, env, sr, mix["speech_band_hz"], mix["foley_duck_db"], mix["foley_band_cut_db"])
    track += read_stereo(sources["voice"], sr, count)
    track *= amplitude(reference["makeup_db"])
    reduction = limit(track, sr, mix, mix["ceiling_dbtp"] - .15)
    wav = folder / "dialogue-foley.wav"
    write24(wav, sr, track)
    levels = meter(wav)
    if levels["true_peak_db"] > min(mix["ceiling_dbtp"], pipeline["audit"]["max_true_peak_db"]):
        raise ValueError(f"Peak exceeds review ceiling: {levels}")
    return wav, {"sha256": sha256(wav), "sample_rate": sr, "samples": count,
                 "levels": levels, "limiter": reduction, "makeup_db": reference["makeup_db"]}


def bitstream(path):
    return sp.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:v:0",
        "-c:v", "copy", "-f", "hash", "-hash", "sha256", "-"], text=True).strip().split("=")[1]


def review(master: Path, pipeline, bitrate: str):
    """Bind variants to the exact audited source. Never re-encode the video."""
    group = master.parent
    audit = read(master.with_suffix(".audit.json"))
    reference = read(group / "foley_report.json")
    if (sha256(master) != audit["sha256"] or
            audit["alignment"]["timeline_sha256"] != reference["timeline_sha256"] or
            sha256(pipeline["paths"]["audio_mix"]) != reference["mix_sha256"]):
        raise ValueError("Movie, audit, dialogue and Foley must be from the same edit")
    dimensions = movie_info(master)
    if dimensions[-1] != total_output_frames(pipeline, dimensions[-2]):
        raise ValueError("Unexpected picture length")
    clips = group / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    result = {"movie_sha256": audit["sha256"], "video_sha256": bitstream(master),
              "mix_sha256": reference["mix_sha256"], "timeline_sha256": reference["timeline_sha256"]}
    with TemporaryDirectory(dir=clips) as tmp:
        folder = Path(tmp)
        wav, result["dialogue"] = dialogue_track(pipeline, folder, reference)
        for name in ("picture", "dialogue-foley"):
            dest = folder / (name + ".mp4")
            inputs, audio = [], ["-an"]
            if name == "dialogue-foley":
                inputs = ["-i", str(wav)]
                audio = ["-map", "1:a:0", "-c:a", "aac", "-b:a", bitrate]
            sp.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(master), *inputs,
                    "-map", "0:v:0", "-c:v", "copy", *audio,
                    "-movflags", "+faststart", str(dest)], check=True)
            if movie_info(dest) != dimensions or bitstream(dest) != result["video_sha256"]:
                raise ValueError(f"Different video stream in {dest}")
            result[name] = sha256(dest)
        report = folder / "review-tracks.json"
        report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        for file in (wav, folder / "picture.mp4", folder / "dialogue-foley.mp4", report):
            file.replace(clips / file.name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("movie", type=Path, help="Audited MP4 inside its review edition")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--audio-bitrate", default="256k")
    args = parser.parse_args()
    review(args.movie, load_pipeline(args.config), args.audio_bitrate)
